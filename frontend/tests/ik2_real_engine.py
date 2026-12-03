#!/usr/bin/env python3
"""Inkling 2 Mini through the HTTP server on a real GPU: every K/V format and decode path a user can start.

    python3 frontend/tests/ik2_real_engine.py build/bin/unbiased-strata build/bin/strata-ik2 MODEL.gguf \\
        [--draft mtp.safetensors] [--out DIR] [--only CASE,CASE] [--compare OTHER/results.json]

One server start per case.  A case sends three greedy requests (a first turn, the same conversation continued, an
unrelated conversation) and fails if any does not answer in time, if the engine dies, or if the case's own check
fails.  The speculative cases also need drafts to have been accepted.  `results.json` in --out holds every reply;
--compare checks them against another run's (the same cases on another build: nothing but the fix should differ).

Needs a CUDA card with room for the model's experts (the resident cases skip themselves when the engine reports
resident=0).  No test in `make test` starts a real engine; this is the one to run before merging an ik2 change.
"""
import argparse, json, os, re, socket, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path

TUNE = {"IK2_GATE_BF16": "1", "IK2_GATE_TILE": "64", "IK2_Q8_UNROLL": "1", "IK2_BATCH_PREFILL": "1", "IK2_STATS": "1"}
FIRST = "List the first eight prime numbers, comma separated, nothing else."
SECOND = "Now the next four, same format."
OTHER = "Write one sentence about lighthouses."
LONG = "Write a Python function that checks whether a string is a palindrome, with a docstring and three asserts."

# name, env, engine args, wants the drafter, expectation ("ok" or the text the engine must die with)
CASES = [
    ("fp8",            {"IK2_KV": "fp8"}, [], False, "ok"),
    ("fp8-draft",      {"IK2_KV": "fp8", "IK2_DRAFT_CTX": "65536"}, [], True, "ok"),
    ("f16",            {"IK2_KV": "f16"}, [], False, "ok"),
    ("f16-draft",      {"IK2_KV": "f16", "IK2_DRAFT_CTX": "65536"}, [], True, "ok"),
    ("fp8-suffix",     {"IK2_KV": "fp8", "IK2_SUFFIX": "64"}, [], False, "ok"),
    ("fp8-slots2",     {"IK2_KV": "fp8"}, ["--slots", "2"], False, "ok"),
    ("q4",             {"IK2_KV": "q4"}, [], False, "ok"),
    ("q4-slots2",      {"IK2_KV": "q4"}, ["--slots", "2"], False, "ok"),
    ("q2",             {"IK2_KV": "q2"}, [], False, "ok"),
    ("q4-draft",       {"IK2_KV": "q4"}, [], True, "--draft with IK2_KV=q4 / q2"),
    ("q2-draft",       {"IK2_KV": "q2"}, [], True, "--draft with IK2_KV=q4 / q2"),
    ("fp8-slots2-draft", {"IK2_KV": "fp8"}, ["--slots", "2"], True, "--slots with --draft"),
]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(url, body, timeout):
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def chat(url, messages, max_tokens, timeout):
    r = post(url, {"model": "inkling-2-mini", "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                   "reasoning_effort": "none"}, timeout)
    return r["choices"][0]["message"].get("content") or "", r["choices"][0].get("finish_reason"), r.get("usage", {})


def run_case(a, name, env, extra, drafter, expect, out):
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    log_path = out / f"{name}.log"
    cmd = [a.server, "--engine", a.engine, "-m", a.model, "--alias", "inkling-2-mini", "--host", "127.0.0.1",
           "--port", str(port), "--threads", "8", "--", "--model", a.model, "--max-context", str(a.ctx),
           "--chunk", "512", "--threads", "8", *extra]
    if drafter:
        cmd += ["--draft", a.draft]
    row = {"case": name, "expect": expect, "pass": False}
    t0 = time.time()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, env={**os.environ, **TUNE, **env}, stdout=log, stderr=subprocess.STDOUT)
        try:
            ready = False
            while time.time() - t0 < a.load_timeout and proc.poll() is None:
                try:
                    h = json.loads(urllib.request.urlopen(url + "/health", timeout=3).read())
                    if h.get("status") == "ok" and h.get("loaded", True):
                        ready = True
                        break
                except (urllib.error.URLError, OSError, ValueError):
                    pass
                time.sleep(2)
            text = lambda: log_path.read_text(errors="replace")
            row["load_s"] = round(time.time() - t0, 1)
            if expect != "ok":      # a combination the engine has to refuse, promptly and with its reason
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
                row["exit"] = proc.poll()
                row["pass"] = (not ready) and proc.poll() not in (None, 0) and expect in text()
                row["why"] = "" if row["pass"] else f"ready={ready} exit={proc.poll()} message_seen={expect in text()}"
                return row
            if not ready:
                row["why"] = f"not ready after {row['load_s']} s (exit {proc.poll()})"
                return row
            m = re.search(r"engine info: resident=(\d)", text())
            row["resident"] = int(m.group(1)) if m else None
            replies = []
            convo = [{"role": "user", "content": FIRST}]
            c1, f1, u1 = chat(url, convo, 64, a.timeout)
            convo += [{"role": "assistant", "content": c1}, {"role": "user", "content": SECOND}]
            c2, f2, u2 = chat(url, convo, 64, a.timeout)
            c3, f3, u3 = chat(url, [{"role": "user", "content": OTHER}], 64, a.timeout)
            c4, f4, u4 = chat(url, [{"role": "user", "content": LONG}], 400, a.timeout)
            # (the first conversation again: with --slots it is still held, without it is read back)
            c5, f5, u5 = chat(url, convo, 64, a.timeout)
            replies = [c1, c2, c3, c4, c5]
            row["replies"] = replies
            row["finish"] = [f1, f2, f3, f4, f5]
            row["completion_tokens"] = [u.get("completion_tokens") for u in (u1, u2, u3, u4, u5)]
            if proc.poll() is not None:
                row["why"] = f"the server exited ({proc.poll()}) while answering"
                return row
            h = json.loads(urllib.request.urlopen(url + "/health", timeout=5).read())
            problems = []
            if not all(r.strip() for r in replies):
                problems.append("an empty reply")
            if "2, 3, 5, 7, 11, 13, 17, 19" not in c1.replace("\n", " "):
                problems.append(f"first reply is not the primes: {c1[:80]!r}")
            if c2 != c5:
                problems.append("the continued conversation answered differently when sent again")
            if h.get("status") != "ok":
                problems.append(f"health after: {h}")
            if drafter:
                acc = [int(x) for x in re.findall(r"speculative: \d+ windows, (\d+) of \d+ drafts accepted", text())]
                row["drafts_accepted"] = acc[-1] if acc else 0
                if row["resident"] == 0:
                    row["skipped"] = "resident=0: the drafter does not run off the resident path"
                elif not acc or acc[-1] == 0:
                    problems.append("no draft was accepted")
            row["pass"] = not problems
            row["why"] = "; ".join(problems)
            return row
        except Exception as e:   # (a request that timed out or was refused: the bug this file exists for looked so)
            row["why"] = f"{type(e).__name__}: {e}"[:300]
            tail = log_path.read_text(errors="replace").strip().splitlines()[-3:]
            row["log_tail"] = [t[:200] for t in tail]
            return row
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            row["s"] = round(time.time() - t0, 1)
            time.sleep(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("server"), ap.add_argument("engine"), ap.add_argument("model")
    ap.add_argument("--draft"), ap.add_argument("--out", default="ik2-real-engine-out"), ap.add_argument("--only")
    ap.add_argument("--ctx", type=int, default=32768), ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--load-timeout", type=int, default=600), ap.add_argument("--compare")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    only = set(a.only.split(",")) if a.only else None
    rows = []
    for name, env, extra, drafter, expect in CASES:
        if (only and name not in only) or (drafter and not a.draft):
            continue
        row = run_case(a, name, env, extra, drafter, expect, out)
        rows.append(row)
        print(("PASS " if row["pass"] else "FAIL ") + name + (f"  [{row['why']}]" if row.get("why") else "")
              + (f"  drafts accepted {row['drafts_accepted']}" if "drafts_accepted" in row else "")
              + (f"  resident={row['resident']}" if row.get("resident") is not None else "") + f"  {row.get('s')} s",
              flush=True)
        (out / "results.json").write_text(json.dumps(rows, indent=1))
    bad = [r["case"] for r in rows if not r["pass"]]
    if a.compare:
        other = {r["case"]: r for r in json.loads(Path(a.compare).read_text())}
        for r in rows:
            o = other.get(r["case"])
            if not o or "replies" not in r or "replies" not in o:
                continue
            same = r["replies"] == o["replies"]
            print(("SAME " if same else "DIFF ") + r["case"] + " against " + a.compare, flush=True)
            if not same:
                bad.append(r["case"] + ":compare")
    print(f"{len(rows) - len([r for r in rows if not r['pass']])} of {len(rows)} cases passed"
          + (f"; failed: {', '.join(bad)}" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
