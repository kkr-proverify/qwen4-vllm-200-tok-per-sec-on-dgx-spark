#!/usr/bin/env python3
"""Run a few well-known prompts against the server, check the answers, and save every streamed chunk with its
arrival time, so scripts/demo_render.py can replay it as a video at real speed.

    scripts/demo_record.py [--base-url URL] [--out demo.json]

Python standard library only. Greedy decoding (temperature 0), so a re-run gives the same text.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

HUMANEVAL_0 = '''from typing import List


def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ Check if in given list of numbers, are any two numbers closer to each other than
    given threshold.
    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)
    False
    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)
    True
    """
'''
HUMANEVAL_0_TESTS = '''
def check(candidate):
    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3) == True
    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05) == False
    assert candidate([1.0, 2.0, 5.9, 4.0, 5.0], 0.95) == True
    assert candidate([1.0, 2.0, 5.9, 4.0, 5.0], 0.8) == False
    assert candidate([1.0, 2.0, 3.0, 4.0, 5.0, 2.0], 0.1) == True
    assert candidate([1.1, 2.2, 3.1, 4.1, 5.1], 1.0) == True
    assert candidate([1.1, 2.2, 3.1, 4.1, 5.1], 0.5) == False

check(has_close_elements)
'''

PROMPTS = [
    {
        "name": "GSM8K #1 (grade-school math)",
        "prompt": "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins "
                  "for her friends every day with four. She sells the remainder at the farmers' market daily for $2 "
                  "per fresh duck egg. How much in dollars does she make every day at the farmers' market? "
                  "End with the final answer as a number.",
        "check": ("number", 18),
    },
    {
        "name": "Letter counting",
        "prompt": "How many times does the letter r appear in the word strawberry? End with the final answer as a number.",
        "check": ("number", 3),
    },
    {
        "name": "Logic puzzle",
        "prompt": "Sally (a girl) has 3 brothers. Each brother has 2 sisters. How many sisters does Sally have? "
                  "End with the final answer as a number.",
        "check": ("number", 1),
    },
    {
        "name": "Modular arithmetic",
        "prompt": "What is the remainder when 2^100 is divided by 7? End with the final answer as a number.",
        "check": ("number", 2),
    },
    {
        "name": "HumanEval/0 (code, checked with the official tests)",
        "prompt": "Complete this Python function. Reply with the full function in one ```python code block.\n\n"
                  + HUMANEVAL_0,
        "check": ("humaneval", HUMANEVAL_0_TESTS),
    },
]


def thermal_headroom():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu.tlimit", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return float(out.splitlines()[0])
    except Exception:
        return None


def last_number(text):
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    nums = re.findall(r"-?\d+(?:\.\d+)?", boxed[-1] if boxed else text.replace(",", ""))
    return float(nums[-1]) if nums else None


def run_humaneval(text, tests):
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    code = blocks[-1] if blocks else text
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write("from typing import List\n" + code + "\n" + tests)
    r = subprocess.run([sys.executable, "-I", f.name], capture_output=True, text=True, timeout=30)
    return r.returncode == 0, (r.stderr.strip().splitlines() or [""])[-1]


def stream(base_url, model, prompt, max_tokens):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"{base_url}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    events, usage = [], {}
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            t = time.perf_counter() - start
            for choice in chunk.get("choices", []):
                d = choice.get("delta", {})
                r = d.get("reasoning") or d.get("reasoning_content")
                if r:
                    events.append([round(t, 4), "r", r])
                if d.get("content"):
                    events.append([round(t, 4), "c", d["content"]])
    return events, usage, time.perf_counter() - start


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b-s")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--min-headroom", type=float, default=10.0, help="stop if the GPU is closer than this to its limit (°C)")
    ap.add_argument("--out", default="demo.json")
    a = ap.parse_args()

    stream(a.base_url, a.model, "Say hi.", 16)  # warmup
    results = []
    for p in PROMPTS:
        h = thermal_headroom()
        if h is not None and h < a.min_headroom:
            sys.exit(f"stopping: GPU is {h:.0f} °C from its thermal limit")
        events, usage, total = stream(a.base_url, a.model, p["prompt"], a.max_tokens)
        answer = "".join(e[2] for e in events if e[1] == "c")
        kind, expected = p["check"]
        if kind == "number":
            got = last_number(answer)
            ok, detail = got == expected, f"expected {expected}, got {got:g}" if got is not None else "no number"
        else:
            ok, detail = run_humaneval(answer, expected)
            detail = "7/7 official tests pass" if ok else f"tests fail: {detail}"
        toks = usage.get("completion_tokens", 0)
        first = events[0][0] if events else 0
        rate = (toks - 1) / (events[-1][0] - first) if len(events) > 1 and events[-1][0] > first else 0
        results.append({**{k: p[k] for k in ("name", "prompt")}, "events": events, "tokens": toks,
                        "decode_tok_s": rate, "ttft_s": first, "total_s": total, "ok": ok, "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {p['name']}: {toks} tokens, {rate:.0f} tok/s, {total:.1f} s ({detail})",
              flush=True)
    meta = {"model": a.model, "gpu_headroom_end": thermal_headroom()}
    with open(a.out, "w") as f:
        json.dump({"meta": meta, "results": results}, f)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
