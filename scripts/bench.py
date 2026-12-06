#!/usr/bin/env python3
"""Single-stream decode speed check for the qwen4s-spark server (Python stdlib only).

Streams two chat completions (prose/reasoning and code) and reports decode tok/s, measured from the first generated
token to the last, so prompt processing is excluded. Speculative decoding speed depends on the content: code is
much more predictable than prose, so it decodes faster.
"""
import argparse
import json
import time
import urllib.request

PROMPTS = {
    "prose": "Explain how a B-tree insertion works, step by step.",
    "code": "Write a Python implementation of an LRU cache with tests.",
}


def stream(base_url, model, prompt, max_tokens):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(f"{base_url}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    first = last = None
    tokens = 0
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                tokens = chunk["usage"]["completion_tokens"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                if any(delta.get(k) for k in ("content", "reasoning", "reasoning_content", "tool_calls")):
                    now = time.perf_counter()
                    first = first or now
                    last = now
    if first is None or last <= first or tokens < 2:
        raise RuntimeError("no tokens were generated")
    # The first token arrives at `first`; the remaining tokens - 1 are decoded between first and last.
    return {"ttft_s": first - start, "tokens": tokens, "decode_tok_s": (tokens - 1) / (last - first)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b-s")
    ap.add_argument("--max-tokens", type=int, default=512)
    a = ap.parse_args()

    stream(a.base_url, a.model, "Say hi.", 16)  # warmup
    for name, prompt in PROMPTS.items():
        r = stream(a.base_url, a.model, prompt, a.max_tokens)
        print(f"{name:>5}: {r['decode_tok_s']:6.1f} tok/s decode  ({r['tokens']} tokens, TTFT {r['ttft_s']:.2f} s)",
              flush=True)


if __name__ == "__main__":
    main()
