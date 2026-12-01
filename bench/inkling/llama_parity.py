"""strata-ik2 against mainline llama.cpp on the same quant (two layouts of one GGUF): greedy ids and teacher-forced logits.

python3 llama_parity.py --strata build/bin/strata-ik2 --ref ./llama_ref \
    --model OLD_LAYOUT.gguf --ref-model NEW_LAYOUT.gguf --prompt prompt.ids [--gen 64] [--cache-gb 3] [--kv f16]

llama.cpp (bench/inkling/llama_ref.cpp, CPU arithmetic unless --ngl) generates --gen tokens greedily from the
prompt's ids; strata-ik2 generates its own, then is teacher-forced over llama.cpp's continuation.  Printed: the
length of the common prefix of the two greedy continuations, and over the forced positions the top-1 agreement, the
KL (reference to strata, nats, over the engine's vocabulary) and both perplexities of llama.cpp's greedy tokens.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def ids(text):
    return [int(x) for x in text.replace("\n", ",").split(",") if x.strip()]


def log_softmax(rows):
    lp = rows.astype(np.float64)
    lp -= lp.max(axis=1, keepdims=True)
    return lp - np.log(np.exp(lp).sum(axis=1, keepdims=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for a in ("strata", "ref", "model", "ref-model", "prompt"):
        ap.add_argument("--" + a, required=True)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--cache-gb", default="3")
    ap.add_argument("--ctx", default="8192")
    ap.add_argument("--kv", default="f16")
    ap.add_argument("--ngl", default="0")
    ap.add_argument("--chunk", help="strata-ik2's --chunk (1: the prompt a token at a time, on the token path)")
    ap.add_argument("--tag", default="strata", help="names this run's strata files in --work (the reference's are kept)")
    ap.add_argument("--work")
    ap.add_argument("--json")
    args = ap.parse_args()
    work = Path(args.work or tempfile.mkdtemp(prefix="ik2-llama-parity-"))
    work.mkdir(parents=True, exist_ok=True)
    prompt = ids(Path(args.prompt).read_text())
    (work / "prompt.ids").write_text(",".join(map(str, prompt)))
    (work / "prompt-1.ids").write_text(",".join(map(str, prompt[:-1])))
    env = {**os.environ, "IK2_KV": args.kv}
    strata = [args.strata, "--model", args.model, "--ctx", args.ctx, "--cache-gb", args.cache_gb]
    if args.chunk:
        strata += ["--chunk", args.chunk]

    ref_ids = work / "ref-greedy.ids"
    if not ref_ids.exists():
        out = subprocess.run([args.ref, args.ref_model, str(work / "prompt.ids"), "--gen", str(args.gen),
                              "--ngl", args.ngl], stdout=subprocess.PIPE, check=True, text=True).stdout
        ref_ids.write_text(out.strip().splitlines()[-1])
    targets = ids(ref_ids.read_text())
    ref_logits = work / "ref.f32"
    if not ref_logits.exists():
        subprocess.run([args.ref, args.ref_model, str(work / "prompt.ids"), "--force", str(ref_ids), "--logits",
                        str(ref_logits), "--ngl", args.ngl], check=True, stdout=subprocess.DEVNULL)

    out = subprocess.run(strata + ["--tokens", "@" + str(work / "prompt.ids"), "--gen", str(args.gen)], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True, text=True).stdout
    (work / (args.tag + "-greedy.log")).write_text(out)
    mine = ids([l for l in out.splitlines() if l.startswith("generated:")][-1].split(":")[1].replace(" ", ","))
    prefix = next((i for i, (a, b) in enumerate(zip(mine, targets)) if a != b), min(len(mine), len(targets)))

    (work / "force.ids").write_text(",".join(map(str, [prompt[-1], *targets])))
    st_logits = work / (args.tag + ".f32")
    with (work / (args.tag + "-forced.log")).open("w") as log:
        subprocess.run(strata + ["--tokens", "@" + str(work / "prompt-1.ids"), "--gen", str(len(targets) + 1)],
                       env={**env, "IK2_FORCE": str(work / "force.ids"), "IK2_LOGITS_OUT": str(st_logits)},
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    n = len(targets)
    q_raw = np.fromfile(st_logits, dtype="<f4").reshape(n, -1)
    p_raw = np.fromfile(ref_logits, dtype="<f4").reshape(n, -1)
    v = q_raw.shape[1]   # (the engine's vocabulary: the model's unpadded one)
    p_all = log_softmax(p_raw)
    pad_mass = float(np.exp(p_all[:, v:]).sum(axis=1).max()) if p_raw.shape[1] > v else 0.0
    p, q = log_softmax(p_raw[:, :v]), log_softmax(q_raw)
    kl = (np.exp(p) * (p - q)).sum(axis=1)
    t = np.array(targets)
    rows = np.arange(n)
    res = dict(prompt_tokens=len(prompt), targets=n, greedy_common_prefix=prefix, strata_greedy=mine,
               ref_greedy=targets, top1_agree=int((p.argmax(1) == q.argmax(1)).sum()), mean_kl=float(kl.mean()),
               max_kl=float(kl.max()), median_kl=float(np.median(kl)),
               ref_ppl=float(np.exp(-p[rows, t].mean())), strata_ppl=float(np.exp(-q[rows, t].mean())),
               max_abs_logit_diff=float(np.abs(p_raw[:, :v] - q_raw).max()),
               ref_vocab=int(p_raw.shape[1]), strata_vocab=int(v), ref_max_mass_past_strata_vocab=pad_mass,
               cache_gb=args.cache_gb, kv=args.kv, chunk=args.chunk, work=str(work))
    print(json.dumps(res))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
