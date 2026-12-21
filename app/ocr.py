from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Any, Callable

# 日期带：顶部 28% + 底部 28%（各平台日期/水印基本落在两端；未命中回退整图）
_TOP_BAND = 0.28
_BOTTOM_START = 0.72
_MIN_BAND_HEIGHT = 200  # 过小的图不走分带，直接整图识别


@dataclass(frozen=True)
class TextBlock:
    """OCR 文本块及其在图片中的像素坐标。"""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    score: float = 1.0


class OcrError(Exception):
    pass


class OcrEngine:
    def __init__(
        self,
        min_score: float = 0.3,
        *,
        concurrency: int = 1,
        det_limit_side_len: int = 736,
        second_det_limit_side_len: int = 1280,
        intra_op_num_threads: int = 0,
        det_model_type: str = "server",
        rec_model_type: str = "server",
        ocr_version: str = "PP-OCRv5",
        model_root_dir: str = "",
    ) -> None:
        self.min_score = min_score
        self.concurrency = max(1, int(concurrency))
        self.det_limit_side_len = det_limit_side_len
        # 二次 OCR（海报区域/事件词复查）使用更高检测分辨率，避免放大后又被压回 736
        self.second_det_limit_side_len = int(second_det_limit_side_len)
        self._hi_pool: queue.LifoQueue | None = None
        self._hi_lock = threading.Lock()
        # <=0 表示不限制（交给 ONNX Runtime 默认用满可用核，单图更快）；
        # >0 时每个引擎限 N 线程，适合把 concurrency 调大做多图并行
        self.intra_op_num_threads = int(intra_op_num_threads)
        self.det_model_type = det_model_type
        self.rec_model_type = rec_model_type
        self.ocr_version = ocr_version
        self.model_root_dir = model_root_dir
        self._new_api = False
        try:
            import cv2
            import numpy as np  # noqa: F401
        except Exception as e:  # noqa: BLE001
            raise OcrError(f"OCR 依赖未安装: {e}") from e
        self._np = np
        self._cv2 = cv2
        self._pool: queue.LifoQueue = queue.LifoQueue(maxsize=self.concurrency)
        try:
            for _ in range(self.concurrency):
                self._pool.put(self._new_rapid())
        except Exception as e:  # noqa: BLE001
            raise OcrError(f"OCR 引擎初始化失败: {e}") from e

    def _new_rapid(self, det_limit: int | None = None) -> Any:
        limit = self.det_limit_side_len if det_limit is None else int(det_limit)
        try:
            from rapidocr import (
                EngineType,
                LangDet,
                LangRec,
                ModelType,
                OCRVersion,
                RapidOCR,
            )

            self._new_api = True
        except ImportError:
            # 兼容旧依赖 rapidocr-onnxruntime；新环境应安装 rapidocr>=3.8
            from rapidocr_onnxruntime import RapidOCR

            self._new_api = False

        if not self._new_api:
            kwargs: dict[str, Any] = {
                "use_cls": False,
                "det_limit_type": "max",
                "det_limit_side_len": limit,
            }
            if self.intra_op_num_threads > 0:
                t = self.intra_op_num_threads
                kwargs.update(
                    det_intra_op_num_threads=t,
                    rec_intra_op_num_threads=t,
                    cls_intra_op_num_threads=t,
                )
            return RapidOCR(**kwargs)

        det_type = getattr(ModelType, str(self.det_model_type).upper(), None)
        rec_type = getattr(ModelType, str(self.rec_model_type).upper(), None)
        version = getattr(
            OCRVersion, str(self.ocr_version).replace("-", "").upper(), None
        )
        if det_type is None:
            raise OcrError(f"不支持的 OCR_DET_MODEL_TYPE: {self.det_model_type}")
        if rec_type is None:
            raise OcrError(f"不支持的 OCR_REC_MODEL_TYPE: {self.rec_model_type}")
        if version is None:
            raise OcrError(f"不支持的 OCR_VERSION: {self.ocr_version}")
        params: dict[str, Any] = {
            "Global.use_cls": False,
            "Global.text_score": self.min_score,
            "Global.log_level": "warning",
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Det.lang_type": LangDet.CH,
            "Det.model_type": det_type,
            "Det.ocr_version": version,
            "Det.limit_side_len": limit,
            "Det.limit_type": "max",
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Rec.lang_type": LangRec.CH,
            "Rec.model_type": rec_type,
            "Rec.ocr_version": version,
        }
        if self.model_root_dir:
            params["Global.model_root_dir"] = self.model_root_dir
        if self.intra_op_num_threads > 0:
            params["EngineConfig.onnxruntime.intra_op_num_threads"] = self.intra_op_num_threads
        return RapidOCR(params=params)

    def _run(self, img: Any) -> list[str]:
        """从引擎池借一个 RapidOCR 实例做一次推理。"""
        engine = self._pool.get()
        try:
            out = engine(img)
        finally:
            self._pool.put(engine)
        return _parse_result(out, self.min_score)

    def _get_hi_pool(self) -> queue.LifoQueue:
        """高分辨率检测引擎池（懒加载）：与主引擎共用模型文件，仅 Det 长边更大。"""
        if self._hi_pool is None:
            with self._hi_lock:
                if self._hi_pool is None:
                    pool: queue.LifoQueue = queue.LifoQueue(maxsize=self.concurrency)
                    for _ in range(self.concurrency):
                        pool.put(self._new_rapid(self.second_det_limit_side_len))
                    self._hi_pool = pool
        return self._hi_pool

    def _run_blocks(
        self, img: Any, text_score: float | None = None, high_res: bool = False
    ) -> list[TextBlock]:
        """同 _run，但返回带坐标的文本块；text_score 可覆盖置信度阈值。

        high_res=True 时使用 second_det_limit_side_len 的高分辨率检测引擎。
        """
        use_hi = (
            high_res
            and self.second_det_limit_side_len > 0
            and self.second_det_limit_side_len != self.det_limit_side_len
        )
        pool = self._get_hi_pool() if use_hi else self._pool
        engine = pool.get()
        score = self.min_score if text_score is None else float(text_score)
        try:
            if self._new_api and text_score is not None:
                try:
                    out = engine(img, text_score=score)
                except TypeError:
                    out = engine(img)
            else:
                out = engine(img)
        finally:
            pool.put(engine)
        return _parse_blocks(out, score)

    def warmup(self) -> None:
        """启动预热：用一张小图真正跑一次推理，触发模型/线程池初始化，避免首请求背冷启动。"""
        img = self._np.full((64, 64, 3), 255, dtype=self._np.uint8)
        try:
            self._run_blocks(img)
        except Exception:  # noqa: BLE001
            pass
        try:
            if self.second_det_limit_side_len > 0 and self.second_det_limit_side_len != self.det_limit_side_len:
                self._run_blocks(img, high_res=True)
        except Exception:  # noqa: BLE001
            pass

    def extract_blocks(
        self,
        image_bytes: bytes,
        crop: tuple[float, float, float, float] | None = None,
        upscale: float = 1.0,
        enhance: bool = False,
        min_score: float | None = None,
        high_res: bool = False,
    ) -> tuple[list[TextBlock], int, int]:
        """整图 OCR（或按比例裁剪/放大/增强后 OCR），返回 (blocks, 原图宽, 原图高)。

        crop=(rx0, ry0, rx1, ry1)，坐标会映射回原图；用于抖音左下角日期补采、
        海报区域二次 OCR。
        """
        if not image_bytes:
            return [], 0, 0
        arr = self._np.frombuffer(image_bytes, dtype=self._np.uint8)
        img = self._cv2.imdecode(arr, self._cv2.IMREAD_COLOR)
        if img is None:
            raise OcrError("图片无法解码")
        h, w = img.shape[:2]
        x0 = y0 = 0
        sub = img
        if crop is not None:
            rx0, ry0, rx1, ry1 = crop
            x0 = max(0, min(w - 1, int(w * rx0)))
            y0 = max(0, min(h - 1, int(h * ry0)))
            x1 = max(x0 + 1, min(w, int(w * rx1)))
            y1 = max(y0 + 1, min(h, int(h * ry1)))
            sub = img[y0:y1, x0:x1]

        if enhance:
            lab = self._cv2.cvtColor(sub, self._cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = self._cv2.split(lab)
            clahe = self._cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l_ch = clahe.apply(l_ch)
            sub = self._cv2.cvtColor(self._cv2.merge((l_ch, a_ch, b_ch)), self._cv2.COLOR_LAB2BGR)

        scale = max(0.1, float(upscale or 1.0))
        if abs(scale - 1.0) > 1e-3:
            sub = self._cv2.resize(sub, None, fx=scale, fy=scale, interpolation=self._cv2.INTER_CUBIC)

        blocks = self._run_blocks(sub, text_score=min_score, high_res=high_res)
        mapped = [
            TextBlock(
                b.text,
                b.x0 / scale + x0,
                b.y0 / scale + y0,
                b.x1 / scale + x0,
                b.y1 / scale + y0,
                b.score,
            )
            for b in blocks
        ]
        return mapped, w, h

    def extract_texts(
        self,
        image_bytes: bytes,
        stop_when: Callable[[str], bool] | None = None,
    ) -> list[str]:
        """提取图片文字。

        stop_when: 判定某个文本块是否已满足需求（如含合法日期）。传入时启用
        “顶部/底部条带优先、未命中再整图”的两段式识别；不传则直接整图识别。
        """
        if not image_bytes:
            return []
        arr = self._np.frombuffer(image_bytes, dtype=self._np.uint8)
        img = self._cv2.imdecode(arr, self._cv2.IMREAD_COLOR)
        if img is None:
            raise OcrError("图片无法解码")
        h, w = img.shape[:2]

        if stop_when is None or h < _MIN_BAND_HEIGHT:
            return self._run(img)

        top_end = max(1, int(h * _TOP_BAND))
        bottom_start = min(h - 1, int(h * _BOTTOM_START))
        collected: list[str] = []
        for y0, y1 in ((0, top_end), (bottom_start, h)):
            texts = self._run(img[y0:y1, :])
            if not texts:
                continue
            collected.extend(texts)
            if any(stop_when(t) for t in texts):
                return collected

        # 上下条带都未命中：回退整图识别（覆盖图中部出现日期的场景）
        full_texts = self._run(img)
        return full_texts if full_texts else collected


def _bbox(box: Any) -> tuple[float, float, float, float]:
    try:
        pts = [(float(p[0]), float(p[1])) for p in box]
        if not pts:
            return 0.0, 0.0, 0.0, 0.0
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return min(xs), min(ys), max(xs), max(ys)
    except Exception:  # noqa: BLE001
        return 0.0, 0.0, 0.0, 0.0


def _parse_blocks(out: Any, min_score: float) -> list[TextBlock]:
    """兼容 rapidocr 不同版本，提取文字、置信度和 bbox。"""
    blocks: list[TextBlock] = []
    # 新版：返回对象带 txts / scores / boxes
    txts = getattr(out, "txts", None)
    if txts is not None:
        scores = getattr(out, "scores", None)
        boxes = getattr(out, "boxes", None)
        for i, t in enumerate(txts):
            s = float(scores[i]) if scores is not None and i < len(scores) else 1.0
            if not t or s < min_score:
                continue
            box = boxes[i] if boxes is not None and i < len(boxes) else None
            x0, y0, x1, y1 = _bbox(box) if box is not None else (0.0, 0.0, 0.0, 0.0)
            blocks.append(TextBlock(str(t), x0, y0, x1, y1, s))
        return blocks

    # 旧版：返回 (result, elapse)，result 为 [ [box, text, score], ... ] 或 None
    res: Any
    if isinstance(out, tuple):
        res = out[0] if out else None
    elif isinstance(out, list):
        res = out
    else:
        res = None
    if isinstance(res, (list, tuple)):
        for item in res:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            t = item[1]
            s = float(item[2]) if len(item) > 2 else 1.0
            if not t or s < min_score:
                continue
            box = item[0] if item else None
            x0, y0, x1, y1 = _bbox(box) if box is not None else (0.0, 0.0, 0.0, 0.0)
            blocks.append(TextBlock(str(t), x0, y0, x1, y1, s))
    return blocks


def _parse_result(out: Any, min_score: float) -> list[str]:
    return [b.text for b in _parse_blocks(out, min_score)]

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

