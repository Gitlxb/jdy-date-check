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
    allow_private_hosts: bool
    calendar_sync_enabled: bool = True
    calendar_http_timeout_seconds: float = 5.0
    calendar_refresh_days: int = 30
    # ===== 识别方式：deepseek（全量调用 DeepSeek 视觉模型抽取）=====
    recognizer_mode: str = "deepseek"
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"
    deepseek_timeout_seconds: float = 10.0
    deepseek_max_concurrency: int = 10
    # 可选：VisionCache 共享 Redis（与反馈系统同网络）；留空/连不上则退回进程内内存缓存
    redis_url: str = ""


def load_settings() -> Settings:
    return Settings(
        api_token=_get_str("API_TOKEN"),
        max_images=_get_int("MAX_IMAGES", 9),
        image_timeout_seconds=_get_float("IMAGE_TIMEOUT_SECONDS", 2.5),
        max_image_bytes=_get_int("MAX_IMAGE_BYTES", 15 * 1024 * 1024),
        request_deadline_seconds=_get_float("REQUEST_DEADLINE_SECONDS", 13.0),
        cache_ttl_seconds=_get_int("CACHE_TTL_SECONDS", 600),
        cache_max_entries=_get_int("CACHE_MAX_ENTRIES", 512),
        allow_private_hosts=_get_bool("ALLOW_PRIVATE_HOSTS", False),
        calendar_sync_enabled=_get_bool("CALENDAR_SYNC_ENABLED", True),
        calendar_http_timeout_seconds=_get_float("CALENDAR_HTTP_TIMEOUT_SECONDS", 5.0),
        calendar_refresh_days=_get_int("CALENDAR_REFRESH_DAYS", 30),
        recognizer_mode=_get_str("RECOGNIZER_MODE", "deepseek").lower(),
        deepseek_api_key=_get_str("DEEPSEEK_API_KEY"),
        deepseek_base_url=_get_str("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/"),
        deepseek_model=_get_str("DEEPSEEK_MODEL", "deepseek-flash"),
        deepseek_timeout_seconds=_get_float("DEEPSEEK_TIMEOUT_SECONDS", 10.0),
        deepseek_max_concurrency=_get_int("DEEPSEEK_MAX_CONCURRENCY", 10),
        redis_url=_get_str("REDIS_URL"),
    )


settings = load_settings()
