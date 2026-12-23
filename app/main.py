from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date
from typing import Any
from urllib.parse import parse_qs

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import calendar_sync, event_rule
from .config import settings
from .date_rule import extract_first
from .deepseek_vision import DeepSeekError, DeepSeekVisionClient, VisionExtraction
from .event_rule import EventHit, detect_events
from .fetcher import DownloadError, download_image
from .ocr import OcrEngine, TextBlock, detect_poster_bbox
from .platform_date import (
    check_quarter,
    collect_candidates,
    detect_platform,
    infer_year_bare_dates,
    is_official_share,
    is_share_card,
    select_date,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("datecheck")


class _DropHealthzAccessLog(logging.Filter):
    """屏蔽 /healthz 的 uvicorn access 日志（Docker HEALTHCHECK 每 30s 刷屏）。"""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) >= 3:
            if str(args[2]).split("?", 1)[0] == "/healthz":
                return False
        return True


logging.getLogger("uvicorn.access").addFilter(_DropHealthzAccessLog())


# 规则变更后改此版本号，强制旧缓存失效。
_RULE_VERSION = "event-calendar-20261222-5"


@dataclass(frozen=True)
class _CacheEntry:
    """只缓存 OCR 提取事实，不缓存与当天相关的通过/拦截结论。"""

    blocks: tuple[TextBlock, ...]
    width: int
    height: int
    events: tuple[EventHit, ...]
    expire_at: float


class ResultCache:
    def __init__(self, ttl: int, max_entries: int) -> None:
        self._ttl = ttl
        self._max = max_entries
        self._data: dict[str, _CacheEntry] = {}

    def get(self, key: str) -> _CacheEntry | None:
        e = self._data.get(key)
        if e is None:
            return None
        if e.expire_at < time.time():
            self._data.pop(key, None)
            return None
        return e

    def set(
        self,
        key: str,
        blocks: tuple[TextBlock, ...],
        width: int,
        height: int,
        events: tuple[EventHit, ...],
    ) -> None:
        if self._ttl <= 0 or self._max <= 0:
            return
        if len(self._data) >= self._max:
            for k in list(self._data)[: max(1, self._max // 10)]:
                self._data.pop(k, None)
        self._data[key] = _CacheEntry(blocks, width, height, events, time.time() + self._ttl)

    def clear(self) -> None:
        self._data.clear()


class VisionCache:
    """缓存 DeepSeek 信息抽取结果（只缓存事实，不缓存当天结论）。"""

    def __init__(self, ttl: int, max_entries: int) -> None:
        self._ttl = ttl
        self._max = max_entries
        self._data: dict[str, tuple[float, dict]] = {}

    def get(self, key: str) -> dict | None:
        item = self._data.get(key)
        if item is None:
            return None
        expire_at, payload = item
        if expire_at < time.time():
            self._data.pop(key, None)
            return None
        return payload

    def set(self, key: str, payload: dict) -> None:
        if self._ttl <= 0 or self._max <= 0:
            return
        if len(self._data) >= self._max:
            for k in list(self._data)[: max(1, self._max // 10)]:
                self._data.pop(k, None)
        self._data[key] = (time.time() + self._ttl, payload)

    def clear(self) -> None:
        self._data.clear()


cache = ResultCache(settings.cache_ttl_seconds, settings.cache_max_entries)
vision_cache = VisionCache(settings.cache_ttl_seconds, settings.cache_max_entries)
_calendar_guard = asyncio.Lock()
_vision_client: DeepSeekVisionClient | None = None


def get_vision_client() -> DeepSeekVisionClient:
    global _vision_client
    if _vision_client is None:
        _vision_client = DeepSeekVisionClient(
            settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            model=settings.deepseek_model,
            timeout=settings.deepseek_timeout_seconds,
            max_concurrency=settings.deepseek_max_concurrency,
        )
    return _vision_client


def _cache_key(url: str, year: int) -> str:
    # 事件日期按年份解析；跨年时强制换 key，避免复用旧年份的事件日期。
    return hashlib.sha1(f"{_RULE_VERSION}|{year}|{url}".encode("utf-8")).hexdigest()


_engine: OcrEngine | None = None


def get_engine() -> OcrEngine:
    global _engine
    if _engine is None:
        _engine = OcrEngine(
            min_score=settings.ocr_min_score,
            concurrency=settings.ocr_concurrency,
            det_limit_side_len=settings.ocr_det_limit_side_len,
            second_det_limit_side_len=settings.ocr_second_det_limit_side_len,
            intra_op_num_threads=settings.ocr_intra_threads,
            det_model_type=settings.ocr_det_model_type,
            rec_model_type=settings.ocr_rec_model_type,
            ocr_version=settings.ocr_version,
            model_root_dir=settings.ocr_model_root_dir,
        )
    return _engine


@asynccontextmanager
async def lifespan(_: FastAPI):
    store = calendar_sync.load_store()
    event_rule.update_calendar(store)
    if settings.calendar_sync_enabled:
        try:
            today = date.today()
            before = event_rule.get_calendar()
            store = await asyncio.to_thread(
                calendar_sync.ensure_year,
                before,
                today.year,
                settings.calendar_http_timeout_seconds,
                settings.calendar_refresh_days,
            )
            if store is not before:
                event_rule.update_calendar(store)
                cache.clear()
                vision_cache.clear()
            logger.info("日历同步检查完成 years=%s sources=%s",
                        event_rule.loaded_years(),
                        list((store.get("source_status") or {}).keys()))
        except Exception:  # noqa: BLE001
            logger.exception("日历同步失败，沿用本地缓存")
    else:
        logger.info("CALENDAR_SYNC_ENABLED=false，使用本地日历缓存 years=%s", event_rule.loaded_years())

    if not settings.api_token:
        logger.warning("API_TOKEN 未配置：所有 /date-check 请求都会被拒绝")
    mode = (settings.recognizer_mode or "deepseek").lower()
    if mode == "deepseek":
        if not settings.deepseek_api_key:
            logger.warning("DEEPSEEK_API_KEY 未配置：/date-check 将返回识别异常")
        else:
            logger.info(
                "识别模式=deepseek model=%s timeout=%.1fs concurrency=%d",
                settings.deepseek_model, settings.deepseek_timeout_seconds,
                settings.deepseek_max_concurrency,
            )
    else:
        logger.info("识别模式=local（本地 RapidOCR）")
        if settings.api_token:
            try:
                engine = await asyncio.to_thread(get_engine)
                warmup = getattr(engine, "warmup", None)
                if callable(warmup):
                    await asyncio.to_thread(warmup)
                logger.info("OCR 引擎预热完成（含推理）")
            except Exception:  # noqa: BLE001
                logger.exception("OCR 引擎预热失败（首次请求时仍会重试加载）")
    yield


app = FastAPI(title="jdy-date-check", lifespan=lifespan)


def _resp(
    result: str,
    date: str = "",
    text: str = "",
    miss: str = "",
    msg: str = "",
    *,
    pass_count: int = 0,
    fail_count: int = 0,
    pass_idx: str = "",
    count: int = 0,
    summary: str = "",
    items: list | None = None,
    event: str = "",
) -> JSONResponse:
    body: dict = {
        "result": result,
        "pass_count": pass_count,
        "fail_count": fail_count,
        "pass_idx": pass_idx,
        "miss": miss,
        "date": date,
        "text": text,
        "count": count,
        "summary": summary or msg,
        "items": items or [],
    }
    if msg:
        body["msg"] = msg
    if event:
        body["event"] = event
    return JSONResponse(body)


async def _read_form(request: Request) -> dict[str, str]:
    """兼容 x-www-form-urlencoded（简道云前端事件）与 JSON（本地调试）。"""
    ctype = (request.headers.get("content-type") or "").lower()
    body = await request.body()
    if "application/json" in ctype:
        try:
            data = json.loads(body.decode("utf-8", "replace") or "{}")
        except ValueError:
            return {}
        if not isinstance(data, dict):
            return {}
        return {str(k): "" if v is None else str(v) for k, v in data.items()}
    qs = parse_qs(body.decode("utf-8", "replace"), keep_blank_values=True)
    return {k: v[-1] for k, v in qs.items()}


async def _ensure_current_year(today: date) -> None:
    """跨年自动发现：仅当年份缺失/不完整时才联网同步，平时零网络请求。"""
    if not settings.calendar_sync_enabled or event_rule.year_ready(today.year):
        return
    async with _calendar_guard:
        if event_rule.year_ready(today.year):
            return
        before = event_rule.get_calendar()
        try:
            store = await asyncio.to_thread(
                calendar_sync.ensure_year,
                before,
                today.year,
                settings.calendar_http_timeout_seconds,
                settings.calendar_refresh_days,
            )
        except Exception:  # noqa: BLE001
            logger.exception("按需同步当前年份日历失败 year=%s", today.year)
            return
        if store is not before:
            event_rule.update_calendar(store)
            cache.clear()
            vision_cache.clear()
            logger.info("按需同步日历完成 year=%s sources=%s",
                        today.year, list((store.get("source_status") or {}).keys()))


def _merge_blocks(base: list[TextBlock], extra: list[TextBlock]) -> list[TextBlock]:
    seen = {(b.text, round(b.x0), round(b.y0)) for b in base}
    out = list(base)
    for b in extra:
        key = (b.text, round(b.x0), round(b.y0))
        if key not in seen:
            seen.add(key)
            out.append(b)
    return out


def _spatial_texts(blocks: list[TextBlock]) -> list[str]:
    """按 bbox 做行/列聚类拼接，恢复被 OCR 拆成单字块/竖排的连续短语。"""
    out: list[str] = []
    for axis in ("row", "col"):
        if axis == "row":
            items = sorted(blocks, key=lambda b: (b.y0, b.x0))
        else:
            items = sorted(blocks, key=lambda b: (b.x0, b.y0))
        clusters: list[list[TextBlock]] = []
        for b in items:
            placed = False
            for cl in clusters:
                last = cl[-1]
                if axis == "row":
                    span = max(1.0, min(b.y1 - b.y0, last.y1 - last.y0))
                    overlap = min(b.y1, last.y1) - max(b.y0, last.y0)
                else:
                    span = max(1.0, min(b.x1 - b.x0, last.x1 - last.x0))
                    overlap = min(b.x1, last.x1) - max(b.x0, last.x0)
                if overlap >= 0.3 * span:
                    cl.append(b)
                    placed = True
                    break
            if not placed:
                clusters.append([b])
        for cl in clusters:
            if len(cl) < 2:
                continue
            if axis == "row":
                cl.sort(key=lambda b: b.x0)
            else:
                cl.sort(key=lambda b: b.y0)
            out.append("".join(b.text for b in cl))
    return out


def _detect_event_hits(blocks: list[TextBlock], today: date) -> list[EventHit]:
    hits: list[EventHit] = []
    seen: set[str] = set()

    def _add(found: list[EventHit]) -> None:
        for h in found:
            if h.name not in seen:
                seen.add(h.name)
                hits.append(h)

    for b in blocks:
        _add(detect_events(b.text, today=today))
    if not hits:
        _add(detect_events("\n".join(b.text for b in blocks), today=today))
    if not hits:
        for txt in _spatial_texts(blocks):
            _add(detect_events(txt, today=today))
            if hits:
                break
    return hits


_SOLAR_MARKER_RE = re.compile(
    r"(?:24|二十四)\s*(?:节气|solar\s*terms?)|传统节气|节气|SOLAR\s*TERMS", re.IGNORECASE
)


def _infer_marked_solar_event(blocks: list[TextBlock], today: date) -> EventHit | None:
    """节气海报窄兜底：画面明确出现“24节气/传统节气/节气”字样 + 2026 + M/D，
    且该日期恰为 24 节气日 → 仅反推这一个节气事件（不做通用日期→事件反查）。"""
    text = "\n".join(b.text for b in blocks)
    if not _SOLAR_MARKER_RE.search(text):
        return None
    return _infer_bare_solar_event(blocks, today)


def _infer_bare_solar_event(blocks: list[TextBlock], today: date) -> EventHit | None:
    """“2026” + “12/07” → 2026-12-07；仅当该日是 24 节气时反推为事件。"""
    text = "\n".join(b.text for b in blocks)
    dates = infer_year_bare_dates(text)
    cands: list[tuple[date, str]] = []
    for d in dates:
        name = event_rule.solar_term_for_date(d)
        if name:
            cands.append((d, name))
    if not cands:
        return None
    same_year = [c for c in cands if c[0].year == today.year]
    if len(same_year) == 1:
        d, name = same_year[0]
    elif len(cands) == 1:
        d, name = cands[0]
    else:
        return None
    return EventHit(name, d.isoformat(), "solar_term", f"date:{d.isoformat()}")


async def _second_ocr_blocks(
    engine: OcrEngine,
    data: bytes,
    blocks: list[TextBlock],
    platform: str | None,
    selected: Any = None,
    width: int = 0,
    height: int = 0,
    deadline: float = 0.0,
    min_remain: float = 0.0,
    event_check: Any = None,
) -> list[TextBlock]:
    """对海报区域做高分辨率二次 OCR（事件词复查）。

    - 使用 high_res 引擎（检测长边 1280），避免 upscale 又被 736 压回；
    - 微信详情/朋友圈：先宽裁（日期块上方），若仍无事件再用“海报紧框”中等区域高倍放大
      （缩略图小海报只有紧框+高分辨率才读得出“12/07”“大雪/MAJOR SNOW”等）；
    - 其他平台按版面裁海报区；独立海报整图高分辨率再识别；
    - 每张裁剪之间检查剩余预算，`event_check(out)` 为真（已命中事件）时提前停止。
    """
    crops: list[tuple[tuple[float, float, float, float], float]] = []
    target = max(640, int(getattr(engine, "second_det_limit_side_len", 1280) or 1280))

    def _auto_scale(crop: tuple[float, float, float, float]) -> float:
        cw = max(1.0, (crop[2] - crop[0]) * max(1, width))
        ch = max(1.0, (crop[3] - crop[1]) * max(1, height))
        return min(4.0, max(1.0, target / max(cw, ch)))

    if platform == "wechat":
        # 1) 海报矩形定位（白底截图找最大非背景矩形）：紧裁 + 动态放大到检测长边
        bbox = detect_poster_bbox(data)
        if bbox is not None:
            bx0, by0, bx1, by1 = bbox
            mx, my = (bx1 - bx0) * 0.06, (by1 - by0) * 0.04
            pc = (max(0.0, bx0 - mx), max(0.0, by0 - my), min(1.0, bx1 + mx), min(1.0, by1 + my))
            crops.append((pc, _auto_scale(pc)))
        # 2) 发布日期块上方整块海报区（兜底，覆盖未检出矩形/超长海报）
        if selected is not None and height > 0 and getattr(selected, "y0", 0) > 0.2 * height:
            y1 = min(0.95, max(0.25, selected.y0 / height - 0.004))
            bc = (0.0, 0.08, 0.72, y1)
            crops.append((bc, _auto_scale(bc)))
            crops.append(((0.04, max(0.10, y1 - 0.27), 0.58, y1), _auto_scale((0.04, max(0.10, y1 - 0.27), 0.58, y1))))
        else:
            bc = (0.0, 0.08, 0.72, 0.75)
            crops.append((bc, _auto_scale(bc)))
    elif platform == "weibo":
        c = (0.0, 0.10, 1.0, 0.80)
        crops = [(c, _auto_scale(c))]
    elif platform == "xiaohongshu":
        c = (0.0, 0.06, 1.0, 0.80)
        crops = [(c, _auto_scale(c))]
    elif platform == "douyin":
        c = (0.02, 0.06, 0.98, 0.85)
        crops = [(c, _auto_scale(c))]
    else:
        c = (0.0, 0.0, 1.0, 1.0)
        crops = [(c, _auto_scale(c))]
    # 去重（bbox 与固定裁剪可能重合）
    seen_crops: set[tuple[int, int, int, int]] = set()
    uniq_crops: list[tuple[tuple[float, float, float, float], float]] = []
    for crop, sc in crops:
        key = tuple(int(v * 1000) for v in crop)
        if key in seen_crops:
            continue
        seen_crops.add(key)
        uniq_crops.append((crop, sc))

    out = list(blocks)
    for i, (crop, scale) in enumerate(uniq_crops):
        if deadline and i > 0 and deadline - time.perf_counter() < min_remain:
            logger.info("skip extra poster crop crop=%s: remaining < %.1fs", crop, min_remain)
            break
        try:
            extra, _, _ = await asyncio.to_thread(
                engine.extract_blocks,
                data,
                crop=crop,
                upscale=scale,
                enhance=True,
                min_score=0.15,
                high_res=True,
            )
            out = _merge_blocks(out, extra)
        except Exception:  # noqa: BLE001
            logger.warning("poster second ocr failed crop=%s scale=%s", crop, scale)
        if event_check is not None:
            try:
                if event_check(out):
                    break
            except Exception:  # noqa: BLE001
                pass
    return out


async def _check_one_local(
    index: int, url: str, today: date, deadline: float
) -> tuple[int, str, str, str, str, str, str]:
    """返回 (index, status, date, text, msg, detail, event_name)。

    status ∈ ok / nodate / event_mismatch / date_rejected / error。
    事件规则：OCR 命中事件词 → 事件日期必须等于今天。
    普通规则：按平台 UI 区域取“发布日期” → 必须在当前季度且不晚于今天。
    """
    key = _cache_key(url, today.year)
    cached = cache.get(key)
    if cached is not None:
        blocks = list(cached.blocks)
        width, height = cached.width, cached.height
        event_hits = list(cached.events)
    else:
        t_dl = time.perf_counter()
        try:
            data = await download_image(
                url,
                timeout=settings.image_timeout_seconds,
                max_bytes=settings.max_image_bytes,
                allow_private=settings.allow_private_hosts,
            )
            engine = get_engine()
            t_ocr = time.perf_counter()
            blocks, width, height = await asyncio.to_thread(engine.extract_blocks, data)
            logger.info(
                "image=%d download=%dms first_ocr=%dms blocks=%d",
                index,
                int((t_ocr - t_dl) * 1000),
                int((time.perf_counter() - t_ocr) * 1000),
                len(blocks),
            )
        except DownloadError as e:
            return index, "error", "", "", f"download: {e}", "图片下载失败", ""
        except Exception as e:  # noqa: BLE001
            logger.exception("image %s ocr failed", index)
            return index, "error", "", "", f"ocr: {e}", "识别异常", ""

        min_remain = settings.ocr_stage_min_remaining_seconds

        # 抖音：整图没读到左下角日期时，裁剪左下区域二次识别（剩余预算不足则跳过）
        all_text = "\n".join(b.text for b in blocks)
        if detect_platform(all_text) == "douyin":
            pre = collect_candidates(blocks, today)
            if select_date(pre, width, height, "douyin") is None:
                if deadline - time.perf_counter() < min_remain:
                    logger.info("image=%d skip douyin crop: remaining < %.1fs", index, min_remain)
                else:
                    try:
                        t_crop = time.perf_counter()
                        crop_blocks, _, _ = await asyncio.to_thread(
                            engine.extract_blocks, data, (0.0, 0.55, 0.62, 1.0)
                        )
                        blocks = _merge_blocks(blocks, crop_blocks)
                        logger.info(
                            "image=%d douyin_crop=%dms extra=%d",
                            index, int((time.perf_counter() - t_crop) * 1000), len(crop_blocks),
                        )
                    except Exception:  # noqa: BLE001
                        logger.warning("douyin bottom-left crop ocr failed image=%s", index)

        event_hits = _detect_event_hits(blocks, today)
        all_text = "\n".join(b.text for b in blocks)
        platform_pre = detect_platform(all_text)
        selected_pre = select_date(collect_candidates(blocks, today), width, height, platform_pre)
        official_pre = is_official_share(blocks, selected_pre, platform_pre, width) or is_share_card(
            blocks, selected_pre, width, height
        )
        # 节气海报窄兜底（首遍 OCR 已见“节气”字样 + 2026 + M/D 且该日是节气）
        if not event_hits and not official_pre:
            marked = _infer_marked_solar_event(blocks, today)
            if marked is not None:
                event_hits = [marked]
        bare_pre = None
        if not event_hits and not official_pre and selected_pre is None:
            bare_pre = _infer_bare_solar_event(blocks, today)
        # 事件词优先级高于平台日期：只要首遍未命中事件且非服务号/分享卡片豁免，
        # 即使已取到日期/未识别出平台，也要对海报区域做高分辨率二次 OCR 复查事件词
        need_second = not event_hits and not official_pre and bare_pre is None
        if need_second:
            if deadline - time.perf_counter() < min_remain:
                logger.info("image=%d skip second ocr: remaining < %.1fs", index, min_remain)
            else:
                t_second = time.perf_counter()
                blocks = await _second_ocr_blocks(
                    engine,
                    data,
                    blocks,
                    platform_pre,
                    selected_pre,
                    width,
                    height,
                    deadline=deadline,
                    min_remain=min_remain,
                    event_check=lambda bs: bool(_detect_event_hits(bs, today))
                    or _infer_marked_solar_event(bs, today) is not None,
                )
                event_hits = _detect_event_hits(blocks, today)
                if not event_hits:
                    marked = _infer_marked_solar_event(blocks, today)
                    if marked is not None:
                        event_hits = [marked]
                logger.info(
                    "image=%d second_ocr=%dms blocks=%d events=%d",
                    index, int((time.perf_counter() - t_second) * 1000), len(blocks), len(event_hits),
                )
        cache.set(key, tuple(blocks), width, height, tuple(event_hits))

    all_text = "\n".join(b.text for b in blocks)
    platform = detect_platform(all_text)
    candidates = collect_candidates(blocks, today)
    selected = select_date(candidates, width, height, platform)
    # 朋友圈/微信详情：日期后方同行出现“服务号/公众号” → 官方账号分享，
    # 忽略正文/卡片中的事件词，只按发布日期走季度规则。
    official_share = is_official_share(blocks, selected, platform, width) or is_share_card(
        blocks, selected, width, height
    )
    # 微博链接帖：正文仅“🔗 网页链接”（去掉标记后汉字 < 5）→ 即使日期合格也不通过
    if platform == "weibo" and _weibo_link_only(_weibo_caption_local(blocks, selected, height)):
        return index, "link_only", "", "", "", "微博仅分享链接，缺少正文文字", ""

    # 规则兜底：2026 + 12/07（不要求“24节气”字样）→ 仅当日期是节气日时反推事件
    if not event_hits and not official_share and selected is None:
        bare = _infer_bare_solar_event(blocks, today)
        if bare is not None:
            event_hits = [bare]

    today_iso = today.isoformat()
    if event_hits and not official_share:
        bad = [h for h in event_hits if h.date != today_iso]
        if bad:
            bad_desc = "、".join(f"{h.name}（{h.date[5:]}）" for h in bad)
            return (
                index,
                "event_mismatch",
                "",
                "",
                f"event:{bad_desc}|today:{today_iso}",
                f"{bad_desc} 非当天，今天 {today_iso[5:]}",
                ",".join(h.name for h in bad),
            )
        good = event_hits[0]
        return index, "ok", good.date, good.alias, "", "", good.name

    # 普通图片（含服务号/公众号分享）：仅按日期与当前季度判断。
    if selected is None:
        if platform is not None:
            detail = "未识别到平台发布日期（须显示明确日期）"
        else:
            detail = "未识别到日期或当天事件"
        return index, "nodate", "", "", "", detail, ""

    try:
        selected_day = date.fromisoformat(selected.hit.normalized)
    except ValueError:
        return index, "nodate", "", "", "", "日期解析失败", ""
    ok, reason = check_quarter(selected_day, today)
    if not ok:
        return index, "date_rejected", selected_day.isoformat(), selected.hit.raw, "", reason, ""
    return index, "ok", selected_day.isoformat(), selected.hit.raw, "", "", ""


_WEIBO_LINK_ONLY_MIN_HANZI = 5
_HANZI_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_WEIBO_UI_NOISE_RE = re.compile(
    r"^(?:公开|微博正文|发布于.*|来自.*|编辑于.*|.*还没有评论.*|.*快来抢首评.*|.*不错过博主.*|.*开启通知.*)$"
)


def _weibo_link_only(caption_text: str) -> bool:
    """微博链接帖（正文含“网页链接”）去掉链接标记后汉字不足 5 个 → 仅链接、缺正文文案。"""
    s = re.sub(r"\s+", "", caption_text or "")
    if "网页链接" not in s:
        return False
    return len(_HANZI_RE.findall(s.replace("网页链接", ""))) < _WEIBO_LINK_ONLY_MIN_HANZI


def _fmt_ui_markers(markers: list[dict[str, str]] | None) -> str:
    """模型抽取的关键 UI 标记（kind:text:role）压缩为单行日志串。"""
    parts = [
        f"{m.get('kind', '?')}:{m.get('text', '')}:{m.get('role', '')}"[:60]
        for m in (markers or [])[:8]
    ]
    return ",".join(parts) or "-"


def _weibo_caption_local(
    blocks: list[TextBlock] | tuple[TextBlock, ...],
    selected: Any | None,
    height: int,
) -> str:
    """本地 OCR 兜底：取微博日期行下方至操作栏之间的正文（剔除 UI 噪声）。"""
    if not blocks:
        return ""
    start_y: float | None = None
    if selected is not None and getattr(selected, "localized", False):
        start_y = float(selected.y1) - 1.0
    else:
        for b in blocks:
            if "微博正文" in re.sub(r"\s+", "", b.text or ""):
                start_y = float(b.y1) - 1.0
                break
    if start_y is None:
        return ""
    bottom = float(height) * 0.85 if height > 0 else float("inf")
    out: list[str] = []
    for b in sorted(blocks, key=lambda x: (x.y0, x.x0)):
        if b.y0 < start_y:
            continue
        if b.y0 >= bottom:
            break
        text = (b.text or "").strip()
        compact = re.sub(r"\s+", "", text)
        if not compact:
            continue
        # 操作栏/评论占位 = 正文结束
        if (
            re.fullmatch(r"(?:转发|评论|赞|收藏)\d*", compact)
            or ("转发" in compact and "评论" in compact and "赞" in compact)
            or "还没有评论" in compact
            or "抢首评" in compact
        ):
            break
        if _WEIBO_UI_NOISE_RE.match(compact):
            continue
        out.append(text)
    return "\n".join(out)


def _reason_text(status: str, msg: str) -> str:
    if status == "nodate":
        return "未识别到日期或当天事件"
    if status == "event_mismatch":
        return "事件日期非当天"
    if status == "date_rejected":
        return "日期不符合当前季度"
    if status == "timeout":
        return "识别超时"
    if msg.startswith("download:"):
        return "图片下载失败"
    return "识别异常"


def _build_summary(total: int, _passed: list[int], failed_desc: list[str]) -> str:
    """只展示未通过张数与去重后的原因；通过图片与序号不写入说明。"""
    if total <= 0:
        return "未收到图片"
    if not failed_desc:
        return "图片日期校验通过"
    uniq: list[str] = []
    seen: set[str] = set()
    for r in failed_desc:
        reason = (r or "").strip()
        if reason and reason not in seen:
            seen.add(reason)
            uniq.append(reason)
    reasons = "；".join(uniq)
    service_reasons = {"识别超时", "图片下载失败", "识别异常"}
    if uniq and all(u in service_reasons for u in uniq):
        return f"图片日期校验未通过：共{len(failed_desc)}张，{reasons}；请稍后重试"
    return f"图片日期校验未通过：共{len(failed_desc)}张，{reasons}；请删除未通过的图片后重试"


def _model_platform(name: str) -> str | None:
    s = (name or "").strip().lower()
    if not s or s in {"unknown", "other", "none", "null", "未知", "其他"}:
        return None
    if "official" in s or "公众号" in s or "服务号" in s:
        return "wechat_official"
    if "moments" in s or "朋友圈" in s:
        return "wechat_moments"
    if "weibo" in s or "微博" in s:
        return "weibo"
    if "xiaohongshu" in s or "小红书" in s or "xhs" in s:
        return "xiaohongshu"
    if "douyin" in s or "抖音" in s:
        return "douyin"
    if "kuaishou" in s or "快手" in s:
        return "kuaishou"
    if "qzone" in s or "空间" in s:
        return "qzone"
    if "wechat" in s or "微信" in s:
        return "wechat"
    if "relative" in s:
        return "relative"
    return None


async def _check_one_deepseek(
    index: int, url: str, today: date, deadline: float
) -> tuple[int, str, str, str, str, str, str]:
    """全量 DeepSeek 视觉抽取 + 现有 Python 规则判定。

    返回格式与本地模式一致：(index, status, date, text, msg, detail, event_name)。
    """
    key = _cache_key(url, today.year)
    cached = vision_cache.get(key)
    if cached is not None:
        ext = VisionExtraction.from_dict(cached)
    else:
        try:
            data = await download_image(
                url,
                timeout=settings.image_timeout_seconds,
                max_bytes=settings.max_image_bytes,
                allow_private=settings.allow_private_hosts,
            )
        except DownloadError as e:
            return index, "error", "", "", f"download: {e}", "图片下载失败", ""
        try:
            t0 = time.perf_counter()
            ext = await get_vision_client().extract(data, deadline=deadline)
            logger.info(
                "image=%d deepseek=%dms platform=%s official=%s post_date=%r events=%s poster_chars=%d link_icon=%s markers=%s",
                index,
                int((time.perf_counter() - t0) * 1000),
                ext.platform,
                ext.is_official_share,
                ext.post_date_text,
                [e.get("name") for e in ext.events],
                len(ext.poster_text),
                ext.link_icon_present,
                _fmt_ui_markers(ext.ui_markers),
            )
        except Exception as e:  # noqa: BLE001
            logger.exception("image %s deepseek extract failed", index)
            return index, "error", "", "", f"deepseek: {e}", "AI 识别失败", ""
        vision_cache.set(key, ext.to_dict())

    combined = "\n".join(
        x for x in (ext.caption_text, ext.poster_text, ext.post_date_text) if x
    )
    event_hits: list[EventHit] = []
    seen: set[str] = set()

    def _add(found: list[EventHit]) -> None:
        for h in found:
            if h.name not in seen:
                seen.add(h.name)
                event_hits.append(h)

    # 1) 模型直接抽取的事件词（已限定为日历事件；再经日历别名归一校验）
    for ev in ext.events:
        text = " ".join(str(x) for x in (ev.get("name"), ev.get("evidence")) if x)
        if text.strip():
            _add(detect_events(text, today=today))
    # 2) 用模型抽取出的文案/海报文字再过一遍正则事件匹配
    if not event_hits and combined:
        _add(_detect_event_hits([TextBlock(combined, 0, 0, 0, 0)], today))
    # 3) 节气海报窄兜底（24节气字样 + 2026 + M/D）
    if not event_hits and combined:
        marked = _infer_marked_solar_event([TextBlock(combined, 0, 0, 0, 0)], today)
        if marked is not None:
            event_hits = [marked]

    platform = _model_platform(ext.platform)
    official_share = bool(ext.is_official_share) or platform == "wechat_official"
    if platform is None and not official_share and combined:
        platform = detect_platform(combined)

    # 微博/QQ空间链接帖：判定以正文文字为准（去"网页链接"后汉字 < 5 拦截）；
    # 模型抽取的 link_icon_present / ui_markers 仅记录日志辅助，不参与拦截判定
    if platform in ("weibo", "qzone"):
        link_only = _weibo_link_only(ext.caption_text)
        logger.info(
            "image=%d link_only=%s link_icon=%s markers=%s",
            index, link_only, ext.link_icon_present, _fmt_ui_markers(ext.ui_markers),
        )
        if link_only:
            return index, "link_only", "", "", "", "仅分享链接，缺少正文文字", ""

    # 代码兜底：微博/QQ空间正文带"网页链接"→ 视为公众号分享（走季度）
    if not official_share and platform in ("weibo", "qzone") and "网页链接" in combined:
        official_share = True

    post_hit = extract_first(ext.post_date_text, today=today) if ext.post_date_text else None
    today_iso = today.isoformat()

    # 微信/企微朋友圈详情页准入：出现相对时间（1分钟前/刚刚）→ 非详情页，整体不通过
    if platform in ("wechat_moments", "wechat") and not official_share and ext.relative_time_text:
        return index, "nodate", "", "", "", "请进入朋友圈详情页截图（相对时间无效）", ""

    if event_hits and not official_share:
        if platform in ("weibo", "kuaishou"):
            # 有页面日期的平台：页面发布日期必须等于今天（与海报事件日期一致）
            if post_hit is None:
                return index, "nodate", "", "", "", "未识别到平台发布日期（须显示明确日期）", ""
            if post_hit.normalized != today_iso:
                return index, "date_rejected", post_hit.normalized, post_hit.raw, "", "页面发布日期非当天", ""
        bad = [h for h in event_hits if h.date != today_iso]
        if bad:
            bad_desc = "、".join(f"{h.name}（{h.date[5:]}）" for h in bad)
            return (
                index,
                "event_mismatch",
                "",
                "",
                f"event:{bad_desc}|today:{today_iso}",
                f"{bad_desc} 非当天，今天 {today_iso[5:]}",
                ",".join(h.name for h in bad),
            )
        good = event_hits[0]
        return index, "ok", good.date, good.alias, "", "", good.name

    # 普通图片（含服务号/公众号/分享卡片）：按页面发布日期走季度规则
    if post_hit is None:
        if platform is not None:
            detail = "未识别到平台发布日期（须显示明确日期）"
        else:
            detail = "未识别到日期或当天事件"
        return index, "nodate", "", "", "", detail, ""
    try:
        selected_day = date.fromisoformat(post_hit.normalized)
    except ValueError:
        return index, "nodate", "", "", "", "日期解析失败", ""
    ok, reason = check_quarter(selected_day, today)
    if not ok:
        return index, "date_rejected", selected_day.isoformat(), post_hit.raw, "", reason, ""
    return index, "ok", selected_day.isoformat(), post_hit.raw, "", "", ""


async def _check_one(
    index: int, url: str, today: date, deadline: float
) -> tuple[int, str, str, str, str, str, str]:
    mode = (settings.recognizer_mode or "deepseek").lower()
    if mode == "deepseek":
        return await _check_one_deepseek(index, url, today, deadline)
    return await _check_one_local(index, url, today, deadline)


@app.post("/date-check")
async def date_check(request: Request) -> JSONResponse:
    """逐张检测图片是否含合法日期或当天事件，返回逐张结果与中文说明。

    事件词（节气/节日/纪念日等）：命中后要求事件日期严格等于服务器当天。
    普通图片：按平台 UI 区域取发布日期，要求在当前季度内且不晚于今天。
    最终业务规则：所有图片都必须通过才允许提交；本接口不做图片删除或提交后处理。
    """
    t0 = time.perf_counter()
    today = date.today()
    client_ip = request.client.host if request.client else "-"

    if not settings.api_token:
        return _resp("异常", msg="server token not configured", summary="校验服务未配置密钥")
    token = request.headers.get("x-token", "")
    if not hmac.compare_digest(token, settings.api_token):
        logger.warning("unauthorized ip=%s", client_ip)
        return _resp("异常", msg="unauthorized", summary="校验服务鉴权失败，请联系管理员")

    await _ensure_current_year(today)
    form = await _read_form(request)
    raw = form.get("imgs", "")
    # 兼容逗号/空白分隔（简道云图片字段文本可能是空格拼接，组合函数可能是逗号）
    urls = [u for u in re.split(r"[,\s]+", raw.strip()) if u]
    if not urls:
        return _resp("异常", msg="imgs 为空", summary="未收到图片，请上传后再试")
    if len(urls) > settings.max_images:
        return _resp(
            "异常",
            msg=f"图片数量超过上限 {settings.max_images}",
            summary=f"图片数量超过上限 {settings.max_images} 张，请减少后重试",
        )

    total = len(urls)
    deadline = t0 + settings.request_deadline_seconds
    tasks = [
        asyncio.create_task(_check_one(i, u, today, deadline)) for i, u in enumerate(urls, start=1)
    ]
    results: dict[int, tuple[int, str, str, str, str, str, str]] = {}
    pending: set[asyncio.Task] = set(tasks)
    try:
        done, pending = await asyncio.wait(
            tasks, timeout=max(0.0, deadline - time.perf_counter()), return_when=asyncio.ALL_COMPLETED
        )
        for t in done:
            r = t.result()
            results[r[0]] = r
    finally:
        for p in pending:
            p.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    items: list[dict] = []
    passed: list[int] = []
    missed: list[int] = []
    failed_desc: list[str] = []
    has_error = False
    first_date = ""
    first_text = ""
    first_event = ""
    for idx in range(1, total + 1):
        res = results.get(idx)
        if res is None:
            missed.append(idx)
            has_error = True
            items.append({"i": idx, "r": "异常", "msg": "timeout"})
            failed_desc.append("识别超时")
            continue
        _idx, status, d, txt, msg, detail, event_name = res
        if status == "ok":
            passed.append(idx)
            item = {"i": idx, "r": "通过", "d": d, "t": txt}
            if event_name:
                item["e"] = event_name
            items.append(item)
            if not first_date:
                first_date, first_text, first_event = d, txt, event_name
        elif status == "nodate":
            missed.append(idx)
            items.append({"i": idx, "r": "未识别"})
            failed_desc.append(detail)
        elif status == "event_mismatch":
            missed.append(idx)
            items.append({"i": idx, "r": "未通过", "e": event_name, "msg": detail})
            failed_desc.append(detail)
        elif status in ("date_rejected", "link_only"):
            missed.append(idx)
            items.append({"i": idx, "r": "未通过", "msg": detail})
            failed_desc.append(detail)
        else:
            missed.append(idx)
            has_error = True
            items.append({"i": idx, "r": "异常", "msg": (msg or "")[:160]})
            failed_desc.append(_reason_text(status, msg or ""))

    pass_count = len(passed)
    fail_count = len(missed)
    summary = _build_summary(total, passed, failed_desc)
    if pass_count == total:
        result = "通过"
    elif pass_count > 0:
        result = "部分通过"
    elif has_error:
        result = "异常"
    else:
        result = "未通过"

    elapsed = int((time.perf_counter() - t0) * 1000)
    logger.info(
        "result=%s ip=%s count=%d passed=%d pass_idx=%s miss=%s elapsed=%dms summary=%s",
        result, client_ip, total, pass_count,
        ",".join(map(str, passed)) or "-", ",".join(map(str, missed)) or "-", elapsed, summary,
    )
    return _resp(
        result,
        first_date,
        first_text,
        ",".join(map(str, missed)),
        pass_count=pass_count,
        fail_count=fail_count,
        pass_idx=",".join(map(str, passed)),
        count=total,
        summary=summary,
        items=items,
        event=first_event,
    )


@app.get("/healthz")
async def healthz() -> dict:
    cal = event_rule.calendar_summary()
    today = date.today()
    return {
        "status": "ok",
        "ocr_loaded": _engine is not None,
        "token_configured": bool(settings.api_token),
        "recognizer_mode": (settings.recognizer_mode or "deepseek").lower(),
        "deepseek_key_configured": bool(settings.deepseek_api_key),
        "deepseek_model": settings.deepseek_model,
        "calendar_years": cal["years"],
        "calendar_current_year_ready": event_rule.year_ready(today.year),
        "calendar_generated_at": cal["generated_at"],
        "calendar_sources": {
            k: (v.get("status") if isinstance(v, dict) else str(v))
            for k, v in (cal.get("source_status") or {}).items()
        },
    }
