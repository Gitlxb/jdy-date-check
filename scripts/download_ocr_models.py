"""构建镜像时预下载 PP-OCRv5 server 模型，避免容器首次请求联网下载。"""
from __future__ import annotations

import os

import numpy as np
from rapidocr import (
    EngineType,
    LangDet,
    LangRec,
    ModelType,
    OCRVersion,
    RapidOCR,
)


def _enum(enum_cls, name: str, field: str):
    value = getattr(enum_cls, name.strip().upper(), None)
    if value is None:
        raise SystemExit(f"Unsupported {field}: {name!r}")
    return value


root = os.getenv("OCR_MODEL_ROOT_DIR", "/app/models")
det_type = _enum(ModelType, os.getenv("OCR_DET_MODEL_TYPE", "server"), "OCR_DET_MODEL_TYPE")
rec_type = _enum(ModelType, os.getenv("OCR_REC_MODEL_TYPE", "server"), "OCR_REC_MODEL_TYPE")
version = _enum(
    OCRVersion,
    os.getenv("OCR_VERSION", "PP-OCRv5").replace("-", ""),
    "OCR_VERSION",
)

params = {
    "Global.model_root_dir": root,
    "Global.use_cls": False,
    "Global.log_level": "warning",
    "Det.engine_type": EngineType.ONNXRUNTIME,
    "Det.lang_type": LangDet.CH,
    "Det.model_type": det_type,
    "Det.ocr_version": version,
    "Det.limit_side_len": 736,
    "Det.limit_type": "max",
    "Rec.engine_type": EngineType.ONNXRUNTIME,
    "Rec.lang_type": LangRec.CH,
    "Rec.model_type": rec_type,
    "Rec.ocr_version": version,
}
engine = RapidOCR(params=params)
# 触发检测/识别模型加载与下载
engine(np.full((64, 64, 3), 255, dtype=np.uint8))
print(f"OCR models ready: {root} ({version.value}/{det_type.value}+{rec_type.value})")
