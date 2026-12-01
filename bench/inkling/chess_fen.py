#!/usr/bin/env python3
"""Board screenshot -> FEN piece placement, scored per square, against an OpenAI-compatible server.

    chess_fen.py --positions chess10.json --img DIR --server http://HOST:PORT --out rows.jsonl [--effort none]

positions: a JSON list of {id, fen, is3d, orientation, kind, ...}; the picture is DIR/<id>.png.
One row a board is appended to --out (finished ids are skipped on a re-run), then a summary is printed.
The prompt and the scoring are those of the chess-fen-vision set this was first run on, so rows compare.
"""
import argparse, base64, json, os, re, time, urllib.request

PROMPT = ("This is a screenshot of a chess position. Write the position as the piece-placement field of a FEN string: "
          "ranks 8 down to 1 separated by '/', files a to h within each rank, uppercase for White, lowercase for Black, "
          "digits for runs of empty squares. The board may be shown from White's side or from Black's side; use the "
          "coordinate labels on the board to tell which. End your reply with one line containing only the FEN piece placement.")


def expand(f):
    rows = f.split('/')
    if len(rows) != 8:
        return None
    out = []
    for r in rows:
        s = ''.join('.' * int(c) if c.isdigit() else c for c in r)
        if len(s) != 8:
            return None
        out.append(s)
    return ''.join(out)


def score(truth, text):
    t = expand(truth)
    base = {'parsed': False, 'exact': False, 'squares': 0, 'pieces_right': 0, 'pieces_true': sum(c != '.' for c in t)}
    cands = re.findall(r'(?<![\w/])([pnbrqkPNBRQK1-8]{1,8}(?:/[pnbrqkPNBRQK1-8]{1,8}){7})(?![\w/])', text or '')
    if not cands:
        return dict(base, answer=None)
    a = expand(cands[-1])
    if a is None:
        return dict(base, answer=cands[-1])
    return {'parsed': True, 'exact': a == t, 'squares': sum(x == y for x, y in zip(a, t)),
            'pieces_right': sum(x == y and y != '.' for x, y in zip(a, t)), 'pieces_true': base['pieces_true'],
            'flipped_exact': a[::-1] == t, 'answer': cands[-1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--positions', required=True)
    ap.add_argument('--img', required=True)
    ap.add_argument('--server', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='inkling-2-mini')
    ap.add_argument('--effort', default='none', help="reasoning_effort (none, minimal, low, medium, high, ...)")
    ap.add_argument('--max-tokens', type=int, default=8192)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(l)['id'] for l in open(args.out) if l.strip()}
    for r in json.load(open(args.positions)):
        if r['id'] in done:
            continue
        b64 = base64.b64encode(open(os.path.join(args.img, r['id'] + '.png'), 'rb').read()).decode()
        body = {'model': args.model, 'max_tokens': args.max_tokens, 'temperature': 1.0, 'stream': False,
                'reasoning_effort': args.effort,
                'messages': [{'role': 'user', 'content': [
                    {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + b64}},
                    {'type': 'text', 'text': PROMPT}]}]}
        row = {k: r.get(k) for k in ('id', 'kind', 'fen', 'pieces', 'is3d', 'orientation')}
        row.update(tag=args.tag, effort=args.effort)
        t0 = time.time()
        try:
            req = urllib.request.Request(args.server + '/v1/chat/completions', json.dumps(body).encode(),
                                         {'Content-Type': 'application/json'})
            j = json.load(urllib.request.urlopen(req, timeout=3600))
            m = j['choices'][0]['message']
            u, tm = j.get('usage') or {}, j.get('timings') or {}
            row.update(score(r['fen'], m.get('content') or ''), finish=j['choices'][0].get('finish_reason'),
                       completion_tokens=u.get('completion_tokens'), prompt_tokens=u.get('prompt_tokens'),
                       reasoning_chars=len(m.get('reasoning_content') or ''),
                       prompt_ms=tm.get('prompt_ms'), decode_tok_s=tm.get('predicted_per_second'),
                       content=(m.get('content') or '')[-300:])
        except Exception as e:  # a failed request is a row too: it must not look like a skipped board
            row.update(error=repr(e)[:300], parsed=False, exact=False, squares=0, pieces_right=0,
                       pieces_true=sum(c != '.' for c in expand(r['fen'])))
        row['seconds'] = round(time.time() - t0, 1)
        open(args.out, 'a').write(json.dumps(row) + '\n')
        print(row['id'], '3D' if row['is3d'] else '2D', row['orientation'],
              'ERR ' + row['error'] if 'error' in row else
              f"exact={row['exact']} squares={row['squares']}/64 pieces={row['pieces_right']}/{row['pieces_true']} "
              f"{row['completion_tokens']} tok {row['seconds']} s", flush=True)
    rows = [json.loads(l) for l in open(args.out) if l.strip()]
    n = len(rows)
    if n:
        print(f"{n} boards: exact {sum(r['exact'] for r in rows)}, squares {sum(r['squares'] for r in rows) / (64 * n):.1%}, "
              f"pieces {sum(r['pieces_right'] for r in rows) / max(1, sum(r['pieces_true'] for r in rows)):.1%}, "
              f"errors {sum('error' in r for r in rows)}, mean {sum(r['seconds'] for r in rows) / n:.1f} s")


if __name__ == '__main__':
    main()
