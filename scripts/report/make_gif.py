"""Cut a short GIF for the README from a recording (Pillow).

Example: python scripts/report/make_gif.py recordings/run.mp4 --start 5 --end 15 --width 640 --fps 10
"""
import argparse
import sys
from pathlib import Path

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.paths import DOCS_IMG  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("--start", type=float, default=0.0, help="seconds")
    ap.add_argument("--end", type=float, default=None, help="seconds (default: end of video)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--out", type=Path, default=DOCS_IMG / "demo.gif")
    ap.add_argument("--colors", type=int, default=128, help="palette size (fewer = smaller file)")
    ap.add_argument("--palette", choices=["adaptive", "web"], default="adaptive",
                    help="adaptive = per-frame optimized palette (default), web = fixed palette (smaller, rougher)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        ap.error(f"cannot open {args.input}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) / src_fps
    end = min(args.end, total) if args.end is not None else total
    if end <= args.start:
        ap.error(f"empty range: start {args.start} s, end {end:.2f} s (video is {total:.2f} s)")
    frames, k = [], 0
    while True:
        t = args.start + k / args.fps
        if t >= end:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * src_fps)))
        ok, bgr = cap.read()
        if not ok:
            break
        h, w = bgr.shape[:2]
        bgr = cv2.resize(bgr, (args.width, round(h * args.width / w)), interpolation=cv2.INTER_AREA)
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if args.palette == "web":
            img = img.convert("P", palette=Image.Palette.WEB, dither=Image.Dither.NONE)
        else:
            img = img.quantize(colors=args.colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        frames.append(img)
        k += 1
    cap.release()
    if not frames:
        ap.error("no frames read")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=round(1000 / args.fps),
                   loop=0, optimize=True, disposal=1)
    mb = args.out.stat().st_size / 1e6
    print(f"{args.out}: {len(frames)} frames @ {args.fps:g} fps ({len(frames) / args.fps:.1f} s), "
          f"{frames[0].width}x{frames[0].height}, {mb:.2f} MB")
    if mb > 8:
        print("WARNING: larger than ~8 MB; lower --width / --fps / --colors or shorten the range.")


if __name__ == "__main__":
    main()
