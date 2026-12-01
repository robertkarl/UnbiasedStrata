#!/usr/bin/env python3
"""The K/V cache formats against each other deep in a context: strata-ik2's teacher-forced logits, one run a format.

    for kv in f16 fp8 q4; do
      IK2_KV=$kv IK2_FORCE=force.ids IK2_LOGITS_OUT=$kv.f32 strata-ik2 --model M.gguf --ctx 32768 \
          --tokens @p.ids --gen <len(force.ids)>
    done
    kv_depth_compare.py --force force.ids --ref f16.f32 fp8.f32 q4.f32 [--vocab 200058]

p.ids: the first N - 1 tokens of a long text; force.ids: its tokens N - 1 onward (the first is fed, the rest are
the targets).  Printed for each file against --ref: top-1 agreement, KL (reference to it, nats), its perplexity of
the targets.  This is not the llama.cpp gate (llama_parity.py); it measures what a cache format adds at depth.
"""
import argparse
import numpy as np


def log_softmax(x):
    x = x.astype(np.float64)
    x -= x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--vocab", type=int, default=200058)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    t = np.array([int(v) for v in open(a.force).read().replace("\n", ",").split(",") if v.strip()][1:])
    p = log_softmax(np.fromfile(a.ref, dtype="<f4").reshape(-1, a.vocab)[:len(t)])
    r = np.arange(len(p))
    print(f"{a.ref}: {len(p)} positions, perplexity {np.exp(-p[r, t[:len(p)]].mean()):.4f}")
    for f in a.files:
        q = log_softmax(np.fromfile(f, dtype="<f4").reshape(-1, a.vocab)[:len(p)])
        kl = (np.exp(p) * (p - q)).sum(1)
        print(f"{f}: top-1 {int((p.argmax(1) == q.argmax(1)).sum())}/{len(p)}, KL mean {kl.mean():.5f} "
              f"median {np.median(kl):.5f} max {kl.max():.4f}, perplexity {np.exp(-q[r, t[:len(p)]].mean()):.4f}")


if __name__ == "__main__":
    main()
