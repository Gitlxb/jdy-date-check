"""本地 OCR 回归 / 压测脚本（在开发机或服务器容器内均可运行）。

用法：
    python scripts/bench.py                      # 默认跑 tests/samples
    python scripts/bench.py <图片目录>
    python scripts/bench.py <图片目录> --repeat 3
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.date_rule import extract_first  # noqa: E402
from app.ocr import OcrEngine  # noqa: E402

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    target = Path(args[0]) if args else ROOT / "tests" / "samples"
    repeat = 1
    for a in sys.argv[1:]:
        if a.startswith("--repeat"):
            repeat = int(a.split("=", 1)[1]) if "=" in a else 3
    files = sorted(p for p in target.iterdir() if p.suffix.lower() in EXTS)
    if not files:
        print(f"no images in {target}")
        return 1

    engine = OcrEngine(min_score=0.3, concurrency=1)
    total_all = 0.0
    for r in range(repeat):
        total = 0.0
        for p in files:
            t0 = time.perf_counter()
            texts = engine.extract_texts(
                p.read_bytes(), stop_when=lambda t: extract_first(t) is not None
            )
            hit = None
            for t in texts:
                hit = extract_first(t)
                if hit:
                    break
            if hit is None and len(texts) > 1:
                hit = extract_first("\n".join(texts))
            dt = (time.perf_counter() - t0) * 1000
            total += dt
            if r == 0:
                raw = hit.raw if hit else "-"
                print(f"{p.name:34s} {dt:7.0f} ms  blocks={len(texts):2d}  hit={hit.normalized if hit else '-':12s} raw={raw}")
        total_all += total
        print(f"--- round {r + 1}: {len(files)} images, total {total:.0f} ms, avg {total / len(files):.0f} ms ---")
    print(f"ALL DONE avg total {total_all / repeat:.0f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
