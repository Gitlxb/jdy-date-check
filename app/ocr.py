from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextBlock:
    """文本块及其在图片中的像素坐标（deepseek 模式下用于构造无坐标的文本块）。"""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    score: float = 1.0


def detect_poster_bbox(image_bytes: bytes) -> tuple[float, float, float, float] | None:
    """在朋友圈/详情类白底截图中寻找内嵌海报矩形，返回归一化 (x0,y0,x1,y1)。

    取与背景色差异明显的最大连通区域；找不到返回 None（调用方走固定裁剪兜底）。
    """
    try:
        import cv2
        import numpy as np
    except Exception:  # noqa: BLE001
        return None
    if not image_bytes:
        return None
    img = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    if h < 200 or w < 150:
        return None
    edge = np.concatenate(
        [img[:, : max(2, w // 40)].reshape(-1, 3), img[:, -max(2, w // 40):].reshape(-1, 3)],
        axis=0,
    )
    bg = np.median(edge, axis=0)
    diff = np.linalg.norm(img.astype(np.float32) - bg.astype(np.float32), axis=2)
    mask = (diff > 40).astype(np.uint8) * 255
    mask[: int(h * 0.06), :] = 0
    mask[int(h * 0.94):, :] = 0
    k = max(3, int(w * 0.008))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    n, _labels, stats, _cent = cv2.connectedComponentsWithStats(closed, 8)
    best = None
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 0.03 * w * h or area > 0.75 * w * h:
            continue
        if bw < 0.15 * w or bh < 0.12 * h:
            continue
        ar = bw / max(1, bh)
        if ar < 0.2 or ar > 3.5:
            continue
        if best is None or area > best[0]:
            best = (area, x, y, bw, bh)
    if best is None:
        return None
    _a, x, y, bw, bh = best
    return (x / w, y / h, (x + bw) / w, (y + bh) / h)
