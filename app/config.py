from __future__ import annotations

import os
from dataclasses import dataclass


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _get_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


def _get_str(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


@dataclass(frozen=True)
class Settings:
    api_token: str
    max_images: int
    image_timeout_seconds: float
    max_image_bytes: int
    request_deadline_seconds: float
    cache_ttl_seconds: int
    cache_max_entries: int
    ocr_min_score: float
    ocr_concurrency: int
    ocr_det_limit_side_len: int
    ocr_intra_threads: int
    ocr_second_det_limit_side_len: int
    allow_private_hosts: bool
    calendar_sync_enabled: bool = True
    calendar_http_timeout_seconds: float = 5.0
    calendar_refresh_days: int = 30
    ocr_version: str = "PP-OCRv5"
    ocr_det_model_type: str = "mobile"
    ocr_rec_model_type: str = "mobile"
    ocr_model_root_dir: str = ""
    # 二次 OCR / 抖音裁剪二次识别的剩余预算门槛：剩余不足则跳过，避免整单被拖超时
    ocr_stage_min_remaining_seconds: float = 4.0
    # ===== 识别方式：deepseek（默认，全量调用 DeepSeek 视觉模型抽取）/ local（旧本地 OCR 回滚）=====
    recognizer_mode: str = "deepseek"
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"
    deepseek_timeout_seconds: float = 10.0
    deepseek_max_concurrency: int = 6


def load_settings() -> Settings:
    return Settings(
        api_token=_get_str("API_TOKEN"),
        max_images=_get_int("MAX_IMAGES", 9),
        image_timeout_seconds=_get_float("IMAGE_TIMEOUT_SECONDS", 2.5),
        max_image_bytes=_get_int("MAX_IMAGE_BYTES", 15 * 1024 * 1024),
        request_deadline_seconds=_get_float("REQUEST_DEADLINE_SECONDS", 13.0),
        cache_ttl_seconds=_get_int("CACHE_TTL_SECONDS", 600),
        cache_max_entries=_get_int("CACHE_MAX_ENTRIES", 512),
        ocr_min_score=_get_float("OCR_MIN_SCORE", 0.3),
        ocr_concurrency=_get_int("OCR_CONCURRENCY", 1),
        ocr_det_limit_side_len=_get_int("OCR_DET_LIMIT_SIDE_LEN", 736),
        ocr_intra_threads=_get_int("OCR_INTRA_THREADS", 0),
        ocr_second_det_limit_side_len=_get_int("OCR_SECOND_DET_LIMIT_SIDE_LEN", 1280),
        allow_private_hosts=_get_bool("ALLOW_PRIVATE_HOSTS", False),
        calendar_sync_enabled=_get_bool("CALENDAR_SYNC_ENABLED", True),
        calendar_http_timeout_seconds=_get_float("CALENDAR_HTTP_TIMEOUT_SECONDS", 5.0),
        calendar_refresh_days=_get_int("CALENDAR_REFRESH_DAYS", 30),
        ocr_version=_get_str("OCR_VERSION", "PP-OCRv5"),
        ocr_det_model_type=_get_str("OCR_DET_MODEL_TYPE", "mobile"),
        ocr_rec_model_type=_get_str("OCR_REC_MODEL_TYPE", "mobile"),
        ocr_model_root_dir=_get_str("OCR_MODEL_ROOT_DIR", ""),
        ocr_stage_min_remaining_seconds=_get_float("OCR_STAGE_MIN_REMAINING_SECONDS", 4.0),
        recognizer_mode=_get_str("RECOGNIZER_MODE", "deepseek").lower(),
        deepseek_api_key=_get_str("DEEPSEEK_API_KEY"),
        deepseek_base_url=_get_str("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/"),
        deepseek_model=_get_str("DEEPSEEK_MODEL", "deepseek-flash"),
        deepseek_timeout_seconds=_get_float("DEEPSEEK_TIMEOUT_SECONDS", 10.0),
        deepseek_max_concurrency=_get_int("DEEPSEEK_MAX_CONCURRENCY", 6),
    )


settings = load_settings()
