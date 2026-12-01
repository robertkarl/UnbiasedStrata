#!/usr/bin/env python3
"""--slots: two conversations taking turns on one engine give the tokens each gives alone, and nothing is read twice.

    slots_check.py --strata build/bin/strata-ik2 --model M.gguf --a a.ids --b b.ids [--gen 24] [--ctx 8192]

a.ids, b.ids: two prompts' token ids.  Each conversation is two turns: its prompt, then its prompt, the answer and
the other prompt's first 40 ids as a follow-up.  Run 1: --slots 2, the turns interleaved (A1 B1 A2 B2).  Runs 2, 3:
one conversation alone on a --slots 1 engine.  Checked: every turn's greedy tokens are the same, and an interleaved
second turn starts from what its first held (cached >= the first turn's prompt) - on one slot it would be 0 or the
shared prefix.  Exit 1 on a difference.
"""
import argparse, os, subprocess, sys


def ids(path):
    return [int(x) for x in open(path).read().replace("\n", ",").split(",") if x.strip()]


class Engine:
    def __init__(self, a, slots):
        cmd = [a.strata, "--model", a.model, "--serve-ik2", "--ctx", a.ctx, "--chunk", "512", "--slots", str(slots)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, env={**os.environ, "IK2_KV": a.kv})
        for line in self.p.stdout:
            if line.startswith("@READY"):
                break
        else:
            sys.exit("the engine did not start")

    def gen(self, prompt, n):
        self.p.stdin.write(f"GEN {n} 0 1 1 - {','.join(map(str, prompt))}\n")
        self.p.stdin.flush()
        out = []
        for line in self.p.stdout:
            if line.startswith("@TOK"):
                out.append(int(line.split()[1]))
            elif line.startswith("@END"):
                f = line.split()
                if f[1] == "error":
                    sys.exit("engine: " + line)
                return out, int(f[3])   # tokens, cached
        sys.exit("the engine stopped")

    def close(self):
        self.p.stdin.write("QUIT\n")
        self.p.stdin.flush()
        try:
            self.p.wait(timeout=10)
        except subprocess.TimeoutExpired:   # (the engine has been seen to outlive QUIT)
            self.p.kill()
            self.p.wait()


def main():
    ap = argparse.ArgumentParser()
    for k in ("strata", "model", "a", "b"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--gen", type=int, default=24)
    ap.add_argument("--ctx", default="8192")
    ap.add_argument("--kv", default="fp8")
    a = ap.parse_args()
    pa, pb = ids(a.a), ids(a.b)

    def convo(e, first, follow):
        t1, c1 = e.gen(first, a.gen)
        second = first + t1 + follow
        t2, c2 = e.gen(second, a.gen)
        return (t1, c1), (t2, c2)

    alone = {}
    for name, first, follow in (("A", pa, pb[:40]), ("B", pb, pa[:40])):
        e = Engine(a, 1)
        alone[name] = convo(e, first, follow)
        e.close()
    e = Engine(a, 2)
    a1, _ = e.gen(pa, a.gen)
    b1, _ = e.gen(pb, a.gen)
    a2, ca2 = e.gen(pa + a1 + pb[:40], a.gen)
    b2, cb2 = e.gen(pb + b1 + pa[:40], a.gen)
    e.close()
    bad = 0
    for what, got, want in (("A turn 1", a1, alone["A"][0][0]), ("B turn 1", b1, alone["B"][0][0]),
                            ("A turn 2", a2, alone["A"][1][0]), ("B turn 2", b2, alone["B"][1][0])):
        ok = got == want
        bad += not ok
        print(("ok   " if ok else "FAIL ") + what + f": {len(got)} tokens" + ("" if ok else f"\n  got  {got}\n  want {want}"))
    for what, cached, need in (("A turn 2", ca2, len(pa)), ("B turn 2", cb2, len(pb))):
        ok = cached >= need
        bad += not ok
        print(("ok   " if ok else "FAIL ") + f"{what}: {cached} tokens held (its first prompt: {need})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
