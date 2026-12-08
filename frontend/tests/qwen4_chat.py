"""Exercise Qwen4 through the fork's HTTP surface before collecting timings."""
import json
import sys
from urllib.request import Request, urlopen

base = sys.argv[1]
def call(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as res:
        return json.load(res)

assert call("/props")["engine"] == "strata-poly-qwen4"
for word, tok in [("俱乐部", 104328), ("加拿大", 108918), ("新加坡", 109160)]:
    assert call("/tokenize", {"content": word, "add_special": False})["tokens"] == [tok]
msg = [{"role": "user", "content": "Return just the digits for six times seven."}]
def rendered(effort):
    return call("/apply-template", {"messages": msg, "chat_template_kwargs": {"reasoning_effort": effort}})["prompt"]
assert rendered("low") != rendered("off")
result = call("/completion", {"prompt": [760, 6511, 314, 9338, 369], "temperature": 0, "n_predict": 4})
assert result["content"].lstrip().startswith("Paris"), result["content"]
chat = call("/v1/chat/completions", {"messages": msg, "chat_template_kwargs": {"reasoning_effort": "off"},
                                     "temperature": 0, "max_tokens": 48})
answer = chat["choices"][0]["message"]["content"]
assert answer and "42" in answer, chat
print("CJK whole-piece tokenization, reasoning template, raw greedy generation, chat answer:", answer, flush=True)
