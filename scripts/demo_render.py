#!/usr/bin/env python3
"""Render a recording from scripts/demo_record.py as a video that replays the streamed text at its real speed.

    uv run --with pillow scripts/demo_render.py demo.json docs/demo.gif [--font PATH]
    uv run --with pillow scripts/demo_render.py demo.json docs/demo.mp4

The format follows the file extension. A GIF autoplays inline in a GitHub README; an MP4 is smaller but GitHub only
plays videos uploaded through its web editor. Needs Pillow and ffmpeg (with libx264 for MP4). Text appears at the moment it arrived from the server; only the pauses
between prompts are added. The token count shown while streaming is interpolated from the characters received;
the tok/s shown at the end of each prompt is the measured decode speed.
"""
import argparse
import json
import subprocess
import textwrap

from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
PAD, SIZE, LINE = 28, 18, 25
BG, FG, DIM, ACC, OK, BAD, BAR = "#1a1b26", "#c0caf5", "#565f89", "#7aa2f7", "#9ece6a", "#f7768e", "#24283b"
PAUSE_BEFORE, HOLD_AFTER, SUMMARY = 1.0, 2.5, 6.0
HEADER = "Qwen4-35B-A3B-S on one DGX Spark (GB10)  ·  vLLM + DFlash2 speculative decoding  ·  temperature 0"


def load_font(path, size, bold=False):
    candidates = [path] if path else []
    candidates += ["/usr/share/fonts/TTF/JetBrainsMonoNerdFont-%s.ttf" % ("Bold" if bold else "Regular"),
                   "DejaVuSansMono%s.ttf" % ("-Bold" if bold else "")]
    for c in candidates:
        try:
            return ImageFont.truetype(c, size)
        except OSError:
            continue
    return ImageFont.load_default()


def clean(line):
    """Light markdown: drop bold markers, mark headings."""
    heading = line.startswith("#")
    if heading:
        line = line.lstrip("#").strip()
    return line.replace("**", ""), heading


def wrap(text, cols):
    out = []
    for raw in text.split("\n"):
        line, heading = clean(raw)
        indent = len(line) - len(line.lstrip(" "))
        parts = textwrap.wrap(line, cols, subsequent_indent=" " * indent, drop_whitespace=True,
                              break_on_hyphens=False) or [""]
        out += [(p.rstrip(), heading) for p in parts]
    return out


class Renderer:
    def __init__(self, font_path):
        self.path = font_path
        self.font = load_font(font_path, SIZE)
        self.bold = load_font(font_path, SIZE, bold=True)
        self.cw = self.font.getlength("M")
        self.cols = int((W - 2 * PAD) / self.cw)
        self.rows = (H - 2 * LINE - 3 * PAD) // LINE

    def frame(self, i, n, r, t):
        """Screen for prompt i of n at time t (seconds since the request was sent; None = before)."""
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, W, LINE + PAD], fill=BAR)
        d.text((PAD, PAD // 2), HEADER, font=self.font, fill=DIM)

        events = [e for e in r["events"] if t is not None and e[0] <= t]
        reasoning = "".join(e[2] for e in events if e[1] == "r").strip()
        answer = "".join(e[2] for e in events if e[1] == "c").strip()
        lines = [(f"[{i + 1}/{n}] {r['name']}", ACC, True)]
        lines += [(l, FG, True) for l, _ in wrap("› " + r["prompt"], self.cols)]
        lines.append(("", FG, False))
        if reasoning:
            lines.append(("thinking:", DIM, True))
            lines += [(l, DIM, False) for l, _ in wrap(reasoning, self.cols)]
            lines.append(("", FG, False))
        if answer:
            lines += [(l, FG, h) for l, h in wrap(answer, self.cols)]
        # keep the title visible, scroll the rest so the newest line stays on screen
        if len(lines) > self.rows:
            lines = lines[:1] + lines[-(self.rows - 1):]
        y = LINE + PAD + PAD // 2
        for text, color, bold in lines:
            d.text((PAD, y), text, font=self.bold if bold else self.font, fill=color)
            y += LINE

        # status bar
        d.rectangle([0, H - LINE - PAD, W, H], fill=BAR)
        y = H - LINE - PAD // 2 - 4
        total_chars = sum(len(e[2]) for e in r["events"]) or 1
        done = t is not None and t >= r["events"][-1][0]
        if t is None:
            status, color = "sending…", DIM
        elif not done:
            got = sum(len(e[2]) for e in events)
            toks = round(r["tokens"] * got / total_chars)
            status, color = f"streaming   {toks:4d} tokens   {t:5.2f} s", ACC
        else:
            mark = "✓ PASS" if r["ok"] else "✗ FAIL"
            status = (f"{mark}  {r['detail']}     {r['tokens']} tokens   {r['decode_tok_s']:.0f} tok/s decode   "
                      f"first token {r['ttft_s'] * 1000:.0f} ms   total {r['total_s']:.2f} s")
            color = OK if r["ok"] else BAD
        d.text((PAD, y), status, font=self.bold, fill=color)
        return img

    def summary(self, results):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, W, LINE + PAD], fill=BAR)
        d.text((PAD, PAD // 2), HEADER, font=self.font, fill=DIM)
        big, mid, mid_b = load_font(self.path, 40, bold=True), load_font(self.path, 23), load_font(self.path, 23, bold=True)
        cw, lh = mid.getlength("M"), 34
        passed = sum(r["ok"] for r in results)
        tok = sum(r["tokens"] for r in results)
        dur = sum(r["total_s"] for r in results)
        rows = [f"{r['name'][:52]:<53}{r['tokens']:>7}{r['decode_tok_s']:>7.0f}{r['total_s']:>8.2f}s" for r in results]
        width = cw * (2 + max(len(x) for x in rows))
        x0 = (W - width) / 2
        block = 60 + 20 + lh * (1 + len(results)) + 30 + lh * 3
        y = LINE + PAD + (H - LINE - PAD - block) / 2
        d.text((x0, y), f"{passed}/{len(results)} correct, checked automatically", font=big,
               fill=OK if passed == len(results) else BAD)
        y += 60 + 20
        d.text((x0 + 2 * cw, y), f"{'prompt':<53}{'tokens':>7}{'tok/s':>7}{'total':>9}", font=mid_b, fill=DIM)
        y += lh
        for r, row in zip(results, rows):
            mark, color = ("✓", OK) if r["ok"] else ("✗", BAD)
            d.text((x0, y), mark, font=mid_b, fill=color)
            d.text((x0 + 2 * cw, y), row, font=mid, fill=FG)
            y += lh
        y += 30
        d.text((x0, y), f"{tok} tokens in {dur:.1f} s of generation, one request at a time. Recorded in real time.",
               font=mid, fill=FG)
        y += lh
        d.text((x0, y), "Short, predictable answers accept more draft tokens than long prose,", font=mid, fill=DIM)
        y += lh
        d.text((x0, y), "which decodes at ~100–115 tok/s (scripts/bench.py).", font=mid, fill=DIM)
        return img

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording")
    ap.add_argument("out")
    ap.add_argument("--font")
    a = ap.parse_args()
    results = json.load(open(a.recording))["results"]
    rnd = Renderer(a.font)

    gif = a.out.lower().endswith(".gif")
    fps = 20 if gif else 30  # GIF frame delays are in 1/100 s, so 20 fps (5/100 s) keeps the timing exact
    if gif:
        enc = ["-vf", "split[a][b];[a]palettegen=max_colors=32:stats_mode=full[p];[b][p]paletteuse=dither=none",
               "-loop", "0"]
    else:
        enc = ["-c:v", "libx264", "-preset", "slow", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", *enc, a.out], stdin=subprocess.PIPE)

    def emit(img, frames):
        b = img.tobytes()
        for _ in range(frames):
            ff.stdin.write(b)

    for i, r in enumerate(results):
        emit(rnd.frame(i, len(results), r, None), int(PAUSE_BEFORE * fps))
        end = r["events"][-1][0]
        f = 0
        while f / fps <= end:
            emit(rnd.frame(i, len(results), r, f / fps), 1)
            f += 1
        emit(rnd.frame(i, len(results), r, end), int(HOLD_AFTER * fps))
    emit(rnd.summary(results), int(SUMMARY * fps))
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
