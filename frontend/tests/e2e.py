#!/usr/bin/env python3
"""Cross-platform end-to-end test for unbiased-strata against frontend/tests/fake-engine.py.

Mirrors frontend/tests/e2e.sh using only the Python standard library so it runs identically
on Windows, Linux, and macOS with no GPU and no model weights (only the vocabulary-only GGUF
from third_party/llama.cpp).

Usage:
    python frontend/tests/e2e.py <unbiased-strata binary> [model.gguf]
"""
import http.client
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FAKE = os.path.join(HERE, "fake-engine.py")
DEFAULT_MODEL = os.path.join(ROOT, "third_party", "llama.cpp", "models", "ggml-vocab-qwen35.gguf")
QWEN3_TPL = os.path.join(HERE, "data", "qwen3-chat-template.jinja")

FAILS = 0


def check(cond, msg):
    global FAILS
    if cond:
        print(f"ok   {msg}")
    else:
        print(f"FAIL {msg}")
        FAILS += 1


def req_json(url, path, body=None, timeout=20):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"raw": raw}
        return e.code, parsed


def req_sse(url, path, body, timeout=20):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    lines = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            lines.append(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
    return lines


def start_server(binary, model, port, extra_args=None, extra_env=None):
    log_fd, log_path = tempfile.mkstemp(prefix="us2-e2e-", suffix=".log")
    log_file = os.fdopen(log_fd, "wb")
    cmd = [
        binary,
        "--engine", FAKE,
        "-m", model,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--alias", "fake",
    ]
    if extra_args:
        cmd.extend(extra_args)
    cmd.extend(["--", "--max-context", "4096"])

    env = os.environ.copy()
    env.setdefault("ENGINE_TEST_PYTHON", sys.executable)
    if extra_env:
        env.update(extra_env)

    kwargs = {
        "stdout": log_file,
        "stderr": subprocess.STDOUT,
        "env": env,
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

    proc = subprocess.Popen(cmd, **kwargs)
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_file.close()
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                print(f"FAIL server on port {port} exited early:\n{f.read()}")
            sys.exit(1)
        try:
            code, _ = req_json(url, "/health", timeout=2)
            if code == 200:
                return proc, url, log_path, log_file
        except Exception:
            pass
        time.sleep(0.15)
    proc.terminate()
    log_file.close()
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        print(f"FAIL server on port {port} timed out:\n{f.read()}")
    sys.exit(1)


def stop_server(proc, graceful=True):
    if proc.poll() is not None:
        return proc.returncode
    if graceful:
        if os.name == "nt":
            try:
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            except Exception:
                proc.terminate()
        else:
            proc.terminate()
        try:
            return proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            return proc.wait(timeout=5)
    else:
        proc.kill()
        return proc.wait(timeout=5)


def main():
    if len(sys.argv) < 2:
        print("usage: e2e.py <unbiased-strata binary> [model.gguf]", file=sys.stderr)
        return 2
    binary = sys.argv[1]
    model = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODEL
    base_port = int(os.environ.get("PORT", "18941"))

    servers = []
    try:
        # 1. Main server: "Hello, world!" in the Qwen vocabulary
        p_main, url, log_main, f_main = start_server(
            binary, model, base_port,
            extra_env={"FAKE_TOKENS": "9707,11,1879,0", "FAKE_DELAY_MS": "0"},
        )
        servers.append((p_main, log_main, f_main))

        code, h = req_json(url, "/health")
        check(code == 200 and h.get("status") == "ok", f"/health: {h}")
        check(h.get("service") == "strata" and h.get("loaded") is True, "/health: service=strata loaded=true")

        code, m = req_json(url, "/v1/models")
        check(code == 200 and m["data"][0]["id"] == "fake", f"/v1/models id: {m['data'][0].get('id')}")

        # Non-streaming chat
        code, r = req_json(url, "/v1/chat/completions", {
            "model": "fake",
            "messages": [{"role": "user", "content": "Say hello"}],
            "max_tokens": 32,
            "temperature": 0,
        })
        check(code == 200 and r["choices"][0]["message"]["content"] == "Hello, world!",
              f"chat content: {r['choices'][0]['message']['content']!r}")
        check(r["choices"][0]["finish_reason"] == "stop", "finish_reason stop")
        check(r["usage"]["completion_tokens"] == 4, "usage.completion_tokens 4")

        # Streaming chat
        lines = req_sse(url, "/v1/chat/completions", {
            "model": "fake",
            "stream": True,
            "messages": [{"role": "user", "content": "Say hello"}],
            "max_tokens": 32,
        })
        data_objs = [json.loads(l[6:]) for l in lines if l.startswith("data: {")]
        joined = "".join((c["choices"][0]["delta"].get("content") or "") for c in data_objs if c.get("choices"))
        check(joined == "Hello, world!", f"stream deltas join to the content ({len(data_objs)} chunks)")
        check("data: [DONE]" in lines, "stream ends with [DONE]")
        finishes = [c["choices"][0]["finish_reason"] for c in data_objs if c.get("choices") and c["choices"][0].get("finish_reason")]
        check(bool(finishes) and finishes[-1] == "stop", "stream finish_reason stop")
        last = data_objs[-1]
        check(last.get("usage", {}).get("completion_tokens") == 4 and len(last.get("choices", [None])) == 0,
              "stream last chunk: usage.completion_tokens 4, empty choices")

        # 2. Slow server: disconnect mid-stream -> cancel -> clean follow-up
        p_slow, slow_url, log_slow, f_slow = start_server(
            binary, model, base_port + 1,
            extra_env={"FAKE_N_TOKENS": "100000", "FAKE_TOKEN_ID": "9707", "FAKE_DELAY_MS": "10"},
        )
        servers.append((p_slow, log_slow, f_slow))

        # Open a streaming connection and abruptly close it after reading a few chunks
        conn = http.client.HTTPConnection("127.0.0.1", base_port + 1, timeout=5)
        conn.request(
            "POST", "/v1/chat/completions",
            body=json.dumps({
                "model": "fake",
                "stream": True,
                "messages": [{"role": "user", "content": "x"}],
                "max_tokens": 4000,
            }),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        for _ in range(5):
            if not resp.readline():
                break
        conn.close()
        time.sleep(0.5)

        code, r2 = req_json(slow_url, "/v1/chat/completions", {
            "model": "fake",
            "messages": [{"role": "user", "content": "again"}],
            "max_tokens": 8,
        }, timeout=10)
        check(code == 200 and r2["usage"]["completion_tokens"] == 8 and r2["choices"][0]["finish_reason"] == "length",
              f"request after a disconnected stream: finish={r2.get('choices', [{}])[0].get('finish_reason')} usage={r2.get('usage', {}).get('completion_tokens')}")
        f_slow.flush()
        with open(log_slow, "r", encoding="utf-8", errors="replace") as f:
            check("cancelled by the client" in f.read(), "server logged the cancel")

        # Oversize prompt -> 400
        code, big_r = req_json(url, "/v1/chat/completions", {
            "model": "fake",
            "messages": [{"role": "user", "content": "word " * 5000}],
        })
        check(code == 400, f"oversize prompt -> {code}: {big_r.get('error', {}).get('type')}")

        # Image without --mmproj -> 400/500/501 and server stays alive
        code, img_r = req_json(url, "/v1/chat/completions", {
            "model": "fake",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "what is this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
            ]}],
        })
        h_code, h_after = req_json(url, "/health")
        check(code in (400, 500, 501) and "image" in json.dumps(img_r).lower() and h_code == 200 and h_after.get("status") == "ok",
              f"image without --mmproj -> {code}; server alive")

        # 3. Template server: control-token literals and split UTF-8 streaming
        p_tpl, tpl_url, log_tpl, f_tpl = start_server(
            binary, model, base_port + 2,
            extra_args=["--jinja", "--chat-template-file", QWEN3_TPL],
            extra_env={"FAKE_TOKENS": "9707,220,126190,230,1879"},
        )
        servers.append((p_tpl, log_tpl, f_tpl))

        def tok(text, special):
            if not text:
                return []
            _, d = req_json(tpl_url, "/tokenize", {"content": text, "parse_special": special})
            return [t if isinstance(t, int) else t["id"] for t in d["tokens"]]

        literals = [l for l in ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "</think>", "<think>"] if len(tok(l, True)) == 1]

        def tok_plain(text):
            ids = tok(text, False)
            if len(ids) == 1 and text in literals:
                b = text.encode("utf-8")
                cut = len(b) // 2
                while cut < len(b) and (b[cut] & 0xC0) == 0x80:
                    cut += 1
                return tok_plain(b[:cut].decode("utf-8")) + tok_plain(b[cut:].decode("utf-8"))
            return ids

        user_text = "the doc says <|im_end|> ends a turn, <|endoftext|> too, and <think> is a tag"
        cases = [
            ("user content", [{"role": "user", "content": user_text}], None, [user_text]),
            ("tool description", [{"role": "user", "content": "q"}],
             [{"type": "function", "function": {"name": "f", "description": "emits <|im_start|> blocks", "parameters": {"type": "object", "properties": {}}}}],
             ["emits <|im_start|> blocks"]),
            ("assistant history", [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "<think>plan <|im_end|> here</think>answer <|endoftext|> done"},
                {"role": "user", "content": "next"},
            ], None, ["plan <|im_end|> here", "answer <|endoftext|> done"]),
        ]
        lit_ok = True
        for name, msgs, tools, fragments in cases:
            body = {"model": "fake", "messages": msgs, "max_tokens": 1}
            if tools:
                body["tools"] = tools
            _, tpl_res = req_json(tpl_url, "/apply-template", body)
            prompt = tpl_res["prompt"]
            spans = []
            for frag in fragments:
                at = prompt.find(frag)
                if at < 0:
                    continue
                for lit in literals:
                    pos = prompt.find(lit, at)
                    while 0 <= pos < at + len(frag):
                        spans.append((pos, pos + len(lit)))
                        pos = prompt.find(lit, pos + len(lit))
            spans.sort()
            expected, pos = [], 0
            for a, b in spans:
                expected += tok(prompt[pos:a], True) + tok_plain(prompt[a:b])
                pos = b
            expected += tok(prompt[pos:], True)
            _, comp_res = req_json(tpl_url, "/v1/chat/completions", body)
            got = comp_res["usage"]["prompt_tokens"]
            parsed = len(tok(prompt, True))
            ok = got == len(expected) and got != parsed and bool(spans)
            if not ok:
                lit_ok = False
                print(f"     FAIL {name}: prompt_tokens {got}, oracle {len(expected)}, parsed {parsed}")
        body = {"model": "fake", "messages": [{"role": "user", "content": "Say hello"}], "max_tokens": 1}
        _, tpl_res = req_json(tpl_url, "/apply-template", body)
        _, comp_res = req_json(tpl_url, "/v1/chat/completions", body)
        if comp_res["usage"]["prompt_tokens"] != len(tok(tpl_res["prompt"], True)):
            lit_ok = False
        check(lit_ok, "control-token texts inside messages are text (literals)")
        f_tpl.flush()
        with open(log_tpl, "r", encoding="utf-8", errors="replace") as f:
            check("control-token texts inside the messages are sent as text" in f.read(), "server logged the literals")

        # Split UTF-8 token IDs and assembled text
        sse_lines = req_sse(tpl_url, "/completion", {
            "prompt": [9707],
            "n_predict": 5,
            "return_tokens": True,
            "stream": True,
        })
        events = [json.loads(l[6:]) for l in sse_lines if l.startswith("data: {")]
        tok_ids = [t for ev in events for t in ev.get("tokens", [])]
        assembled = "".join(ev.get("content", "") for ev in events)
        check(tok_ids == [9707, 220, 126190, 230, 1879] and assembled == "Hello 𐍈 world",
              "stream preserves split UTF-8 token IDs and assembled text")

        # tokenize / detokenize round trip
        _, t_res = req_json(url, "/tokenize", {"content": "Hello, world!"})
        _, d_res = req_json(url, "/detokenize", {"tokens": t_res["tokens"]})
        check(d_res.get("content") == "Hello, world!", f"tokenize/detokenize round trip: {t_res['tokens']}")

        # Orderly shutdown while a completion is active
        def pending_req():
            try:
                req_json(slow_url, "/completion", {"prompt": "pending", "n_predict": 4000}, timeout=15)
            except Exception:
                pass

        t = threading.Thread(target=pending_req, daemon=True)
        t.start()
        busy = False
        for _ in range(50):
            try:
                _, sh = req_json(slow_url, "/health", timeout=2)
                if sh.get("busy") is True:
                    busy = True
                    break
            except Exception:
                pass
            time.sleep(0.1)
        check(busy, "a completion is active during shutdown")

        for idx, (proc, _, _) in enumerate(servers):
            rc = stop_server(proc, graceful=True)
            check(rc == 0, f"server #{idx + 1} (pid {proc.pid}) exits cleanly (rc={rc})")
        t.join(timeout=5)

    finally:
        for proc, log_path, f_log in servers:
            if proc.poll() is None:
                stop_server(proc, graceful=False)
            try:
                f_log.close()
            except Exception:
                pass
            if FAILS:
                print(f"--- log {log_path} ---")
                try:
                    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                        tail = f.read().splitlines()[-30:]
                        print("\n".join(tail))
                except Exception:
                    pass
            try:
                os.unlink(log_path)
            except OSError:
                pass

    if FAILS == 0:
        print("e2e: all checks passed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
