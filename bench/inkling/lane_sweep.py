#!/usr/bin/env python3
"""Decode speed of two conversation lanes as the K/V cache grows and the expert cache shrinks to fit.

    lane_sweep.py --strata build/bin/strata-ik2 --model M.gguf --ids long.ids --out rows.jsonl \
        --configs q4:131072,q4:262144,q2:262144 [--depth 12000] [--gen 300] [--slots 2]

A configuration is <IK2_KV>:<context of a lane>.  For each, an engine is started with --slots N; every lane gets its
own --depth tokens of long.ids as a prompt and writes 64 tokens, then (in the same order, so a lane's second turn
comes right after the other lanes ran) a second turn: its prompt, its answer, 40 more ids, --gen tokens written
greedily.  A row a configuration is appended to --out: the engine's K/V and expert-cache sizes and, from its scorecard
lines, each lane's second-turn decode tok/s, hit rate, picks waited for and CPU share, and the tokens it re-read.
Run it under the VRAM cap (bench/inkling/vram-cap) when the cap is what is being measured.
"""
import argparse, json, os, re, subprocess, sys, tempfile, time


def main():
    ap = argparse.ArgumentParser()
    for k in ("strata", "model", "ids", "out", "configs"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--depth", type=int, default=12000)
    ap.add_argument("--gen", type=int, default=300)
    ap.add_argument("--slots", type=int, default=2)
    a = ap.parse_args()
    ids = [x for x in open(a.ids).read().replace("\n", ",").split(",") if x.strip()]
    need = a.slots * (a.depth + 8000)
    if len(ids) < need:
        sys.exit(f"{a.ids}: {len(ids)} ids, {need} needed")
    for cfg in a.configs.split(","):
        kv, ctx = cfg.split(":")
        err = tempfile.NamedTemporaryFile("w+", suffix=".err", delete=False)
        p = subprocess.Popen([a.strata, "--model", a.model, "--serve-ik2", "--ctx", ctx, "--chunk", "512", "--slots",
                              str(a.slots)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True,
                             env={**os.environ, "IK2_KV": kv})
        head = []
        for line in p.stdout:
            head.append(line)
            if line.startswith("@READY"):
                break
        else:
            print(cfg, "the engine did not start:", "".join(head[-3:]), open(err.name).read()[-300:], flush=True)
            open(a.out, "a").write(json.dumps({"config": cfg, "kv": kv, "ctx": int(ctx), "error": "no start"}) + "\n")
            continue

        def gen(prompt, n):
            p.stdin.write(f"GEN {n} 0 1 1 - {','.join(prompt)}\n")
            p.stdin.flush()
            out = []
            for line in p.stdout:
                if line.startswith("@TOK"):
                    out.append(line.split()[1])
                elif line.startswith("@END"):
                    return out, line.split()

        prompts = [ids[i * (a.depth + 8000):i * (a.depth + 8000) + a.depth] for i in range(a.slots)]
        follow = [ids[i * (a.depth + 8000) + a.depth:i * (a.depth + 8000) + a.depth + 40] for i in range(a.slots)]
        first = [gen(pr, 64)[0] for pr in prompts]
        t0 = time.time()
        ends = [gen(prompts[i] + first[i] + follow[i], a.gen)[1] for i in range(a.slots)]
        wall = time.time() - t0
        p.kill()
        p.wait()
        text = "".join(head) + open(err.name).read()
        os.unlink(err.name)
        cards = [json.loads(l[len("scorecard "):]) for l in text.splitlines() if l.startswith("scorecard {")]
        m = re.search(r"kv cache: .*\((\d+\.\d+) GiB", text)
        row = {"config": cfg, "kv": kv, "ctx": int(ctx), "slots": a.slots, "depth": a.depth,
               "kv_gib": float(m.group(1)) if m else None, "turn2_wall_s": round(wall, 2), "lanes": []}
        for i, c in enumerate(cards[-a.slots:]):
            d = c["decode"]
            row.update(cache_slots=c["cache_slots"], experts=c["experts"], residency=c["residency"], cache_mib=c["cache_mib"])
            row["lanes"].append({"tok_s": d["tok_s"], "hit_rate": d["hit_rate"], "waited": d["waited"], "cpu_share": d["cpu_share"],
                                 "tokens": d["tokens"], "pcie_mib_s": d.get("pcie_mib_s"), "reread": c["prefill"]["tokens"],
                                 "prompt": int(ends[i][2]), "cached": int(ends[i][3])})
        row["critical"] = "scorecard CRITICAL" in text
        open(a.out, "a").write(json.dumps(row) + "\n")
        print(cfg, "kv %.2f GiB" % (row["kv_gib"] or 0), "experts", row.get("cache_slots"), "of", row.get("experts"),
              " ".join("lane%d %.1f tok/s hit %.3f" % (i, l["tok_s"], l["hit_rate"]) for i, l in enumerate(row["lanes"])), flush=True)


if __name__ == "__main__":
    main()
