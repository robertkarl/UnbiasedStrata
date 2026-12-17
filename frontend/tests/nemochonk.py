"""Offline regression test for the preview backend, using a two-block GGUF."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

fork = Path(__file__).resolve().parents[2] / "third_party/nemochonk"
sys.path.insert(0, str(fork / "gguf-py"))


def fixture(path):
    import numpy as np
    import gguf

    # GDP + dense, sparse MQA + shortcut MoE. Keep all three streams, the
    # actual GDP state dimensions and top-10 routing. Shrink the index window.
    w = gguf.GGUFWriter(path, "nemochonk")
    w.add_name("tiny-nemochonk")
    w.add_context_length(512)
    w.add_block_count(2)
    w.add_embedding_length(128)
    w.add_head_count(2)
    w.add_head_count_kv([0, 1])
    w.add_key_length(64)
    w.add_value_length(64)
    w.add_feed_forward_length([128, 0])
    w.add_layer_norm_rms_eps(1e-5)
    w.add_layer_norm_eps(1e-6)
    w.add_expert_count(512)
    w.add_expert_used_count(10)
    w.add_expert_shared_count(1)
    w.add_expert_feed_forward_length([0, 64])
    w.add_expert_weights_scale(3.16)
    w.add_expert_weights_norm(True)
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
    w.add_moe_latent_size(32)
    w.add_router_bias_space("score")
    w.add_indexer_head_count(4)
    w.add_indexer_key_length(128)
    w.add_indexer_top_k(32)
    w.add_ssm_conv_kernel(4)
    w.add_ssm_group_count(24)
    w.add_ssm_state_size(128)
    w.add_ssm_time_step_rank(24)
    w.add_ssm_inner_size(1536)
    w.add_hyper_connection_count(3)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("tekken-num3")
    # All byte tokens, plus just enough BPE merges to distinguish digit grouping.
    bytes_ = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    pieces = [chr(b) for b in bytes_] + [chr(256+i) for i in range(256-len(bytes_))]
    pieces += ["<s>", "</s>", "12", "23", "234", "123", "34"]
    w.add_token_list(pieces)
    w.add_token_types([1]*256 + [3, 3] + [1]*5)
    w.add_token_merges(["1 2", "2 3", "23 4", "12 3", "3 4"])
    w.add_bos_token_id(256)
    w.add_eos_token_id(257)
    w.add_chat_template((fork / "models/templates/mistralai-NemoChonk-Nano-95B-A7B-Preview.jinja").read_text())
    rng = np.random.default_rng(41)

    def tensor(name, *shape):
        a = rng.normal(0, 0.05, shape).astype("f4")
        if name.endswith("norm"):
            a.fill(1)
        if name.endswith("_exps"):
            kind = gguf.GGMLQuantizationType.MXFP4
            w.add_tensor(name + ".weight", gguf.quantize(a, kind), raw_dtype=kind)
        else:
            w.add_tensor(name if name.endswith(".bias") else name + ".weight", a)

    tensor("token_embd", len(pieces), 128)
    tensor("output", len(pieces), 128)
    tensor("output_norm", 128)
    tensor("hc_head_read", 3)
    for i in range(2):
        for branch in ("attn", "ffn"):
            tensor(f"blk.{i}.{branch}_norm", 128)
            for op in ("read", "write"):
                tensor(f"blk.{i}.hc_{branch}_{op}", 3)
            tensor(f"blk.{i}.hc_{branch}_mix", 3, 3)
        tensor(f"blk.{i}.attn_output", 128, 1536 if i == 0 else 128)
    for name, shape in {
        "attn_q": (3072, 128), "attn_k": (9216, 128), "attn_v": (4608, 128),
        "attn_gate": (1536, 128), "ssm_conv1d": (16896, 4), "ssm_alpha": (24, 128),
        "ssm_beta": (72, 128), "ssm_a": (24,), "ssm_dt.bias": (24,), "ssm_norm": (1536,),
        "ffn_up": (128, 128), "ffn_down": (128, 128),
    }.items():
        tensor("blk.0." + name, *shape)
    for name, shape in {
        "attn_q": (128, 128), "attn_k": (64, 128), "attn_v": (64, 128),
        "indexer.q_norm": (128,), "indexer.q_norm.bias": (128,),
        "indexer.k_norm": (128,), "indexer.k_norm.bias": (128,),
        "indexer.attn_q_b": (512, 128), "indexer.attn_k": (128, 128), "indexer.proj": (4, 128),
        "hc_moe_read": (3,), "ffn_pre_exp_norm": (128,), "ffn_gate_inp": (512, 128),
        "exp_probs_b.bias": (512,), "ffn_latent_down": (32, 128), "ffn_latent_up": (128, 32),
        "ffn_routed_norm": (32,), "ffn_up_exps": (512, 64, 32), "ffn_down_exps": (512, 32, 64),
        "ffn_up_shexp": (64, 128), "ffn_down_shexp": (128, 64),
    }.items():
        tensor("blk.1." + name, *shape)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def smoke(binary, model):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    def api(route, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(f"http://127.0.0.1:{port}/{route}", data, {"Content-Type": "application/json"})
        with urlopen(req, timeout=30) as response:
            return json.load(response)

    cmd = [binary, "--engine", "strata-nemochonk", "-m", model, "--port", str(port),
           "-c", "512", "-np", "1", "-ngl", os.getenv("CHONK_TEST_NGL", "0"),
           "-t", "2", "--no-warmup", "-lv", "4"]
    with subprocess.Popen(cmd) as server:
        try:
            for _ in range(300):
                if server.poll() is not None:
                    raise RuntimeError("server exited during startup")
                try:
                    if api("health")["status"] == "ok":
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("server startup")
            ids = api("tokenize", {"content": "1234", "add_special": False})["tokens"]
            assert ids == [ord("1")-33, 260], ids
            messages = [{"role": "user", "content": "hello"}]
            prompt = api("apply-template", {"messages": messages})["prompt"]
            assert '"reasoning_effort": "high"' in prompt, prompt
            for n in (12, 72):
                result = api("completion", {"prompt": "x"*n, "n_predict": 3, "temperature": 0})
                assert result["tokens_predicted"] == 3, result
            chat = api("v1/chat/completions", {"messages": messages, "max_tokens": 3, "temperature": 0})
            assert chat["choices"][0]["message"]["role"] == "assistant", chat
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        if len(sys.argv) == 3:
            model = Path(sys.argv[2])
        else:
            model = Path(tmp) / "tiny.gguf"
            fixture(model)
        smoke(sys.argv[1], model)
    print("NemoChonk smoke test passed")
