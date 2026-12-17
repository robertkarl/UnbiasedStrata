"""Compare local NemoChonk server settings, with uncached fixed prompts."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import socket
import statistics
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen


# Run once each, in order, so a persistent expert cache sees topic changes.
MIXED = [
    "Describe how a tide pool changes from dawn to dusk. Include three animals and their adaptations.",
    "Write Python code to merge two sorted iterators lazily, including tests for duplicates and empty inputs.",
    "Explique en français pourquoi le ciel paraît bleu le jour et rouge au coucher du soleil.",
    "Derive the sum of the first n squares using a telescoping series. Show each algebraic step.",
    "Draft a letter from a railway engineer in 1890 to a friend about opening a mountain tunnel.",
    "Give a recipe for sourdough bread with a timeline for a kitchen at 18 degrees Celsius.",
]


def run(args):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    def api(route, body=None, timeout=180):
        data = None if body is None else json.dumps(body).encode()
        req = Request(f"http://127.0.0.1:{port}/{route}", data, {"Content-Type": "application/json"})
        with urlopen(req, timeout=timeout) as res:
            return json.load(res)

    def completion(prompt, count):
        return api("completion", dict(prompt=prompt, temperature=0, n_predict=count,
                                       seed=42, cache_prompt=False, return_tokens=True, ignore_eos=True))

    cmd = [args.binary, "--engine", "strata-nemochonk", "-m", args.model, "-np", "1",
           "-c", "8192", "--host", "127.0.0.1", "--port", str(port), "-lv", "4",
           "--chat-template-file", "third_party/nemochonk/models/templates/mistralai-NemoChonk-Nano-95B-A7B-Preview.jinja",
           *args.flags]
    with tempfile.NamedTemporaryFile(prefix="chonk-", suffix=".log", delete=False) as log:
        print("server log", log.name, flush=True)
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                  env=dict(os.environ, CHONK_GDP_TRACE="1"))
        try:
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError("server exited during load")
                try:
                    if api("health", timeout=2)["status"] == "ok":
                        break
                except OSError:
                    time.sleep(0.5)
            else:
                raise TimeoutError("server startup")

            warm = completion("The capital of France is", 10)
            print("warmup", repr(warm["content"]), flush=True)
            if "Paris" not in warm["content"]:
                raise ValueError("failed warmup sanity check")
            chat = api("v1/chat/completions", dict(
                messages=[dict(role="user", content="What is 17 times 19? Answer only with the number.")],
                temperature=0, max_tokens=128))
            answer = chat["choices"][0]["message"].get("content") or ""
            print("chat contains correct answer", "323" in answer, flush=True)
            if "323" not in answer:
                raise ValueError("chat arithmetic check failed")
            prompt = "A red kite flies above a quiet harbor. " * 32 + "Continue this story in English:"
            rows = []
            for prompt in MIXED if args.mixed else [prompt] * args.repeat:
                result = completion(prompt, 64)
                t = result["timings"]
                if t["cache_n"] or t["predicted_n"] != 64:
                    raise ValueError(t)
                row = dict(prompt=t["prompt_n"], pp=t["prompt_per_second"],
                           tg=t["predicted_per_second"],
                           ids=hashlib.sha256(json.dumps(result["tokens"]).encode()).hexdigest()[:12])
                rows.append(row)
                print(json.dumps(row), flush=True)
            print("medians", {key: round(statistics.median(r[key] for r in rows), 2)
                              for key in ("pp", "tg")}, flush=True)
            if args.long:
                long_prompt = ("Remember that the lighthouse access code is 59371. " +
                               "The tide was low beside the harbor. " * 300 +
                               "The lighthouse access code mentioned above is")
                long = completion(long_prompt, 16)
                print("sparse attention", long["timings"], "retrieved", "59371" in long["content"])
                if long["timings"]["prompt_n"] <= 2048 or "59371" not in long["content"]:
                    raise ValueError("long prompt retrieval failed")
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    text = Path(log.name).read_text(errors="replace")
    if not re.search(r"offloaded [1-9]\d*/\d+ layers to GPU", text):
        raise RuntimeError("no layers offloaded to GPU")
    if os.getenv("CHONK_GDP") in ("8", "16", "32") and "GDP3 decode active" not in text:
        raise RuntimeError("requested GDP kernel never dispatched")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--binary", default="build-frontend/bin/unbiased-strata")
    workload = p.add_mutually_exclusive_group()
    workload.add_argument("--repeat", type=int, default=3)
    workload.add_argument("--mixed", action="store_true", help="six distinct prompts in one server session")
    p.add_argument("--long", action="store_true")
    p.add_argument("model")
    p.add_argument("flags", nargs=argparse.REMAINDER)
    run(p.parse_args())
