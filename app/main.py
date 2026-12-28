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
from datetime import date, timedelta
from typing import Any
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit, urlunsplit

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import calendar_sync, event_rule
from .config import settings
from .date_rule import extract_first
from .deepseek_vision import DeepSeekError, DeepSeekVisionClient, VisionExtraction
from .event_rule import EventHit, detect_events
from .fetcher import DownloadError, download_image
from .ocr import TextBlock
from .platform_date import (
    check_quarter,
    detect_platform,
    infer_year_bare_dates,
    quarter_bounds,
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
_RULE_VERSION = "event-calendar-20261228-15"


class VisionCache:
    """缓存 DeepSeek 信息抽取结果（只缓存事实，不缓存当天结论）。

    配置 REDIS_URL 时用 Redis 跨 worker 共享；未配置或连接失败时退回进程内内存缓存。
    """

    _PREFIX = "jdy:vision:"
    _EMPTY_TTL = 60

    def __init__(self, ttl: int, max_entries: int, redis_url: str = "") -> None:
        self._ttl = ttl
        self._max = max_entries
        self._data: dict[str, tuple[float, dict]] = {}
        self._redis_url = (redis_url or "").strip()
        self._redis: Any = None

    async def _client(self) -> Any:
        if not self._redis_url:
            return None
        if self._redis is None:
            try:
                import redis.asyncio as aioredis
            except Exception:  # noqa: BLE001
                logger.warning("redis 依赖未安装，VisionCache 退回进程内内存缓存")
                self._redis_url = ""
                return None
            try:
                client = aioredis.from_url(
                    self._redis_url,
                    encoding="utf-8",
                    decode_responses=True,
                    socket_connect_timeout=1.0,
                    socket_timeout=1.0,
                )
                await client.ping()
            except Exception as e:  # noqa: BLE001
                logger.warning("Redis 连接失败（%s），VisionCache 退回进程内内存缓存", e)
                self._redis_url = ""
                return None
            self._redis = client
            logger.info("VisionCache 使用 Redis 共享缓存")
        return self._redis

    async def get(self, key: str) -> dict | None:
        client = await self._client()
        if client is not None:
            try:
                raw = await client.get(self._PREFIX + key)
                if raw:
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", "replace")
                    val = json.loads(raw)
                    if isinstance(val, dict):
                        return val
            except Exception as e:  # noqa: BLE001
                logger.warning("vision_cache redis get 失败: %s", e)
        item = self._data.get(key)
        if item is None:
            return None
        expire_at, payload = item
        if expire_at < time.time():
            self._data.pop(key, None)
            return None
        return payload

    async def set(self, key: str, payload: dict) -> None:
        if self._ttl <= 0 or self._max <= 0:
            return
        ttl = self._ttl
        # 空抽取结果（无事件/无日期/无相对时间）短缓存，避免把一次模型漏读固化 10 分钟
        if not (
            payload.get("events")
            or payload.get("post_date_text")
            or payload.get("relative_time_text")
        ):
            ttl = min(ttl, self._EMPTY_TTL)
        client = await self._client()
        if client is not None:
            try:
                await client.setex(
                    self._PREFIX + key,
                    ttl,
                    json.dumps(payload, ensure_ascii=False),
                )
                return
            except Exception as e:  # noqa: BLE001
                logger.warning("vision_cache redis set 失败: %s", e)
        if len(self._data) >= self._max:
            for k in list(self._data)[: max(1, self._max // 10)]:
                self._data.pop(k, None)
        self._data[key] = (time.time() + ttl, payload)

    async def try_lock(self, key: str, ttl: int = 20) -> bool:
        """跨 worker 单飞锁：Redis SET NX EX；无 Redis/异常时返回 True（不阻塞，退回进程内 future 去重）。"""
        client = await self._client()
        if client is None:
            return True
        try:
            return bool(await client.set(self._PREFIX + "lock:" + key, "1", nx=True, ex=ttl))
        except Exception as e:  # noqa: BLE001
            logger.warning("vision_cache redis lock 失败: %s", e)
            return True

    async def release_lock(self, key: str) -> None:
        client = await self._client()
        if client is None:
            return
        try:
            await client.delete(self._PREFIX + "lock:" + key)
        except Exception as e:  # noqa: BLE001
            logger.warning("vision_cache redis unlock 失败: %s", e)

    async def lock_exists(self, key: str) -> bool:
        client = await self._client()
        if client is None:
            return False
        try:
            return bool(await client.exists(self._PREFIX + "lock:" + key))
        except Exception as e:  # noqa: BLE001
            logger.warning("vision_cache redis lock_exists 失败: %s", e)
            return False

    async def clear(self) -> None:
        # 抽取事实与日历无关；Redis 侧交给 TTL 过期，不清空共享库
        self._data.clear()

    async def aclose(self) -> None:
        client, self._redis = self._redis, None
        if client is not None:
            try:
                await client.aclose()
            except Exception:  # noqa: BLE001
                pass


vision_cache = VisionCache(
    settings.cache_ttl_seconds,
    settings.cache_max_entries,
    getattr(settings, "redis_url", ""),
)
_calendar_guard = asyncio.Lock()

# 同 key 单飞（去重并发重复抽取）：进程内 future + Redis 锁（跨 worker）
_VISION_LOCK_TTL = 20
_VISION_WAIT_MAX_SECONDS = 6.0
_VISION_WAIT_POLL_SECONDS = 0.15
_inflight_extracts: dict[str, asyncio.Future] = {}


async def _await_inflight(fut: asyncio.Future, deadline: float) -> dict | None:
    """等待同进程同 key 的抽取 future；超时/失败返回 None（调用方回退自行处理）。"""
    timeout = max(0.2, min(_VISION_WAIT_MAX_SECONDS, deadline - time.perf_counter() - 1.0))
    try:
        return await asyncio.wait_for(asyncio.shield(fut), timeout=timeout)
    except Exception:  # noqa: BLE001
        return None


async def _wait_vision_result(key: str, deadline: float) -> dict | None:
    """跨 worker 单飞：轮询 Redis 缓存等待持锁请求写入结果；对方失败释放锁则提前返回 None。"""
    wait_until = time.perf_counter() + _VISION_WAIT_MAX_SECONDS
    if deadline is not None:
        wait_until = min(wait_until, deadline - 1.0)
    while time.perf_counter() < wait_until:
        await asyncio.sleep(_VISION_WAIT_POLL_SECONDS)
        val = await vision_cache.get(key)
        if val is not None:
            return val
        if not await vision_cache.lock_exists(key):
            return None
    return None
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


_VOLATILE_URL_PARAMS = frozenset({
    "e", "token", "sign", "signature", "expires", "expire",
    "ossaccesskeyid", "x-amz-signature", "x-amz-credential",
    "x-amz-date", "x-amz-expires", "x-amz-signedheaders", "x-amz-security-token",
})


def _normalize_url_for_cache(url: str) -> str:
    """缓存键用的 URL 归一化：去掉签名/过期等易变 query 参数（如简道云 ?e=…&token=…），
    仅保留 scheme/host/path 与稳定参数（如 attname），避免重新签名后缓存失效。"""
    raw = (url or "").strip()
    try:
        parts = urlsplit(raw)
        if not parts.scheme or not parts.netloc:
            return raw
        query = sorted(
            (k, v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if k.lower() not in _VOLATILE_URL_PARAMS
        )
        return urlunsplit(
            (parts.scheme.lower(), parts.netloc.lower(), parts.path, urlencode(query), "")
        )
    except Exception:  # noqa: BLE001
        return raw


def _cache_key(url: str, year: int) -> str:
    # 事件日期按年份解析；跨年时强制换 key，避免复用旧年份的事件日期。
    return hashlib.sha1(
        f"{_RULE_VERSION}|{year}|{_normalize_url_for_cache(url)}".encode("utf-8")
    ).hexdigest()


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
                await vision_cache.clear()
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
        logger.warning("识别模式=local 已移除，仅支持 deepseek；当前 mode=%s", mode)
    try:
        yield
    finally:
        client = _vision_client
        if client is not None:
            await client.aclose()
        await vision_cache.aclose()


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
            await vision_cache.clear()
            logger.info("按需同步日历完成 year=%s sources=%s",
                        today.year, list((store.get("source_status") or {}).keys()))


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


_WEIBO_LINK_ONLY_MIN_HANZI = 5
_HANZI_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
# 时分信号（HH:MM）：微信当天显示"14:20"、QQ显示"今天14:20"，用于季度末放行判断
_TIME_SIGNAL_RE = re.compile(r"(?:[01]?\d|2[0-3])\s*[:：]\s*[0-5]\d")
# 页面日期类平台（UI 会显示发布日期）；抖音/小红书页面只有相对时间，不适用"平台发布日期"文案
_PAGE_DATE_PLATFORMS = {"weibo", "kuaishou", "wechat_moments", "wechat", "wechat_official", "qzone"}
# 快手/抖音纠偏专用 UI 标记：只来自 ui_markers（页面按钮/UI 文字），不扫正文/海报语义文本
_KS_UI_MARKERS = ("作品列表", "抢首评", "看数据")
_DY_UI_MARKERS = ("发布了作品", "更多", "1人赞过")
_DY_UI_STRONG = ("发布了作品", "1人赞过")
# 微博纠偏专用 UI 标记：时间行“M-D 来自 <手机型号>”的“来自”，配底部/计数类标记
_WEIBO_UI_MARKERS = ("转发", "阅读", "推广", "微博正文")


def _ui_marker_sig(markers: list[dict[str, str]] | None) -> str:
    """把模型抽取的 ui_markers 文本拼成 UI 签名（仅页面 UI 标记，不含正文/海报文字）。"""
    return " ".join(
        str(m.get("text") or "").strip()
        for m in (markers or [])
        if str(m.get("text") or "").strip()
    )


def _correct_ks_dy_platform(
    platform: str | None, ui_markers: list[dict[str, str]] | None
) -> str | None:
    """抖音/快手平台纠偏：只认 ui_markers 里的 UI 专属标记，不扫正文/海报文字。

    - 仅当 platform 为 None / kuaishou / douyin 时介入，其它平台原样返回；
    - 快手专属标记（作品列表/抢首评/看数据）优先；
    - 抖音标记（发布了作品/更多/1人赞过）：platform=None 时只认强标记
      （发布了作品/1人赞过），避免其它平台的"更多"等 UI 文字误判为抖音；
    - 无 UI 标记或无结论时原样返回，由后续 detect_platform(combined) 兜底。
    """
    if platform not in (None, "kuaishou", "douyin"):
        return platform
    ui_sig = _ui_marker_sig(ui_markers)
    if not ui_sig:
        return platform
    if any(k in ui_sig for k in _KS_UI_MARKERS):
        return "kuaishou"
    if any(k in ui_sig for k in _DY_UI_MARKERS):
        if platform is None and not any(k in ui_sig for k in _DY_UI_STRONG):
            return platform
        return "douyin"
    return platform


def _correct_weibo_platform(
    platform: str | None, ui_markers: list[dict[str, str]] | None
) -> str | None:
    """微博平台纠偏：模型把微博误判为 qzone / None 时，凭 ui_markers 的微博 UI 特征纠正。

    微博特征：markers 含「来自」（顶部时间行“M-D 来自 <手机型号>”），并含
    「转发 / 阅读 / 推广 / 微博正文」之一；若同时存在 QQ空间详情页头「详情」
    （非 action），不纠正。只认 ui_markers 的 UI 标记，不扫正文/海报文字。
    """
    if platform not in (None, "qzone"):
        return platform
    ui_sig = _ui_marker_sig(ui_markers)
    if not ui_sig or "来自" not in ui_sig:
        return platform
    if "微博正文" in ui_sig:
        return "weibo"
    has_qzone_detail_title = any(
        re.sub(r"\s+", "", str(m.get("text") or "")) == "详情"
        and str(m.get("role") or "").lower() != "action"
        for m in (ui_markers or [])
    )
    if has_qzone_detail_title:
        return platform
    if any(k in ui_sig for k in _WEIBO_UI_MARKERS):
        return "weibo"
    return platform


_VIEWER_TITLE_RE = re.compile(
    r"^(?:"
    r"(?:19|20)\d{2}年\d{1,2}月\d{1,2}日(?:\d{1,2}[:：]\d{2})?"
    r"|\d{1,2}月\d{1,2}日(?:\d{1,2}[:：]\d{2})?"
    r"|(?:昨天|今天)?\d{1,2}[:：]\d{2}"
    r")$"
)


def _wechat_page_flags(ext: VisionExtraction) -> tuple[bool, bool, bool, bool]:
    """微信页面 UI 特征：返回 (页头「详情」, 查看器按钮「详情 >」, 评论输入区, 查看器顶栏时间标题)。

    - detail_title：页头标题「详情」（role 非 action、无箭头）；
    - viewer_btn：底部跳转按钮「详情 >」（含 >/› 或 role=action）；
    - comment_box：底部评论输入区（文本/按钮含「评论」，排除图标 marker 如「评论图标 0」；
      聊天窗口的「发送」按钮不算，避免聊天截图冒充详情页）；
    - viewer_title：图片查看器/预览页顶栏的日期时间标题（2026年12月22日 16:13 / 12月25日 12:35 / 16:13）。
    """
    detail_title = False
    viewer_btn = False
    comment_box = False
    viewer_title = False
    for m in ext.ui_markers or []:
        text = re.sub(r"\s+", "", str(m.get("text") or ""))
        if not text:
            continue
        kind = str(m.get("kind") or "").lower()
        role = str(m.get("role") or "").lower()
        if kind != "icon" and "评论" in text and "图标" not in text:
            comment_box = True
        if "详情" in text:
            has_arrow = ">" in text or "›" in text
            if has_arrow or role == "action":
                viewer_btn = True
            elif text == "详情":
                detail_title = True
        if not viewer_title and _VIEWER_TITLE_RE.fullmatch(text):
            viewer_title = True
    return detail_title, viewer_btn, comment_box, viewer_title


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


def _post_date_hit(ext: VisionExtraction, today: date, platform: str | None = None) -> Any | None:
    """解析页面发布日期：post_date_text → relative_time_text 兜底 → ui_markers 文本兜底。

    1) post_date_text 优先（如 2026-10-01 12:35 / 10-1）；
    2) relative_time_text 兜底只接受「无显式年份的月日/月日+时分」（如 12月25日 12:35、
       12-25 12:35，常见于当年企业微信/微信朋友圈详情页被模型放进 relative_time_text）；
       extract_first 对 昨天 HH:MM / 今天 HH:MM / 纯 HH:MM / X分钟前 解析不出，自动不采用；
    3) ui_markers 文本兜底：模型把日期行只放进 ui_markers 时（如微博顶部时间行
       “10-1 来自 vivo X300 Pro”），逐条 markers 文本解析日期（跳过带显式年份的文本、
       跳过查看器顶栏时间标题）。微信查看器/图片预览页（无详情证据或存在「详情 >」按钮）
       不得用 relative / markers 兜底出日期。
    """
    def _wechat_viewer_blocked() -> bool:
        detail_title, viewer_btn, comment_box, viewer_title = _wechat_page_flags(ext)
        if not (
            platform in ("wechat_moments", "wechat")
            or (platform is None and viewer_title)
        ):
            return False
        return not ((detail_title or comment_box) and not viewer_btn)

    hit = extract_first(ext.post_date_text, today=today) if ext.post_date_text else None
    if hit is None and ext.relative_time_text and not _wechat_viewer_blocked():
        rel_txt = ext.relative_time_text.strip()
        if not re.search(r"(?:19|20)\d{2}\s*年?|(?:19|20)\d{2}[-/.]", rel_txt):
            hit = extract_first(rel_txt, today=today)
    if hit is None and ext.ui_markers and not _wechat_viewer_blocked():
        for m in ext.ui_markers:
            txt = str(m.get("text") or "").strip()
            if not txt:
                continue
            # 带显式年份的文本（如查看器标题 2026年12月22日 16:13）不作为兜底
            if re.search(r"(?:19|20)\d{2}\s*年?|(?:19|20)\d{2}[-/.]", txt):
                continue
            # 查看器顶栏时间标题（如 12月25日 12:35 / 16:13）不作为兜底
            if _VIEWER_TITLE_RE.fullmatch(re.sub(r"\s+", "", txt)):
                continue
            hit = extract_first(txt, today=today)
            if hit is not None:
                break
    return hit


def _quarter_tail_window(today: date, days: int) -> tuple[date, date]:
    """返回当前季度最后 days 天的起止（含季度末 q_end）：days=3 → [q_end-2, q_end]。"""
    _start, q_end = quarter_bounds(today)
    return q_end - timedelta(days=days - 1), q_end


def _relative_display(ext: VisionExtraction) -> tuple[str, str] | None:
    """取页面显示的相对日期原文。

    返回 (label, raw)：label ∈ {"today", "yesterday", "day_before"}；
    raw 为原始显示文本（如 "前天 14:19" / "昨天 14:19" / "14:19" / "今天 14:19"）。
    来源：relative_time_text、post_date_text、ui_markers 的 text。
    """
    sources = [ext.relative_time_text, ext.post_date_text] + [
        str(m.get("text") or "") for m in (ext.ui_markers or [])
    ]
    # 1) 优先显式日期词：今天/昨天/前天 + HH:MM
    for s in sources:
        raw = (s or "").strip()
        if not raw:
            continue
        compact = re.sub(r"\s+", "", raw)
        m = re.search(r"(今天|昨天|前天)(?:[01]?\d|2[0-3])[:：][0-5]\d", compact)
        if m:
            label = {"今天": "today", "昨天": "yesterday", "前天": "day_before"}[m.group(1)]
            return label, raw
    # 2) 纯时分（无日期词）→ 视为当天
    for s in sources:
        raw = (s or "").strip()
        if not raw:
            continue
        compact = re.sub(r"\s+", "", raw)
        if re.fullmatch(r"(?:今天)?(?:[01]?\d|2[0-3])[:：][0-5]\d", compact):
            return "today", raw
    return None


def _relative_text_is_day_or_time(text: str, today: date | None = None) -> bool:
    """relative_time_text 是否为详情页的相对日期显示（可换算/可归当天），而非列表页相对时间。

    真：今天/昨天/前天 HH:MM、纯 HH:MM、或能解析出绝对日期；
    假：刚刚、X分钟前、X小时前、X天前、昨天（无时分）等列表页相对时间。
    """
    s = re.sub(r"\s+", "", text or "")
    if not s:
        return False
    if re.fullmatch(r"(?:今天|昨天|前天)?(?:[01]?\d|2[0-3])[:：][0-5]\d", s):
        return True
    return extract_first(text or "", today=today) is not None


def _wechat_official_caption(ext: VisionExtraction) -> bool:
    """微信页面文案/UI 标记是否出现「公众号」或「服务号」字样（不含海报文字 poster_text）。"""
    text = re.sub(
        r"\s+", "", (ext.caption_text or "") + " " + _ui_marker_sig(ext.ui_markers)
    )
    return "公众号" in text or "服务号" in text


def _quarter_tail_relative_pass(
    platform: str | None, ext: VisionExtraction, today: date
) -> tuple[date, str] | None:
    """季度末窗口内「相对日期显示」放行（仅公众号分享，其余时间走原规则）。

    - QQ空间（正文含“网页链接”，仅链接已在前置 link_only 拦截）：
      today ∈ 季度最后 3 天 [q_end-2, q_end]，截图时间为 今天/昨天/前天 + HH:MM
      （或纯 HH:MM 视作今天）；推算日期须落在 [q_end-2, q_end] 内 → 返回 (推算日期, 原文)；
    - 微信（platform ∈ wechat_moments/wechat/wechat_official）：
      today ∈ 季度最后 2 天 [q_end-1, q_end]，页面文案/UI 含「公众号/服务号」，
      截图时间为 今天/昨天 HH:MM 或纯 HH:MM（不含 前天）→ 返回 (today, 原文)。
    未命中/不满足返回 None。
    """
    rel = _relative_display(ext)
    if rel is None:
        return None
    label, raw = rel
    if platform == "qzone":
        caption_compact = re.sub(r"\s+", "", ext.caption_text or "")
        if "网页链接" not in caption_compact:
            return None
        ws, q_end = _quarter_tail_window(today, 3)
        if not (ws <= today <= q_end):
            return None
        offset = {"today": 0, "yesterday": 1, "day_before": 2}[label]
        computed = today - timedelta(days=offset)
        if ws <= computed <= q_end:
            return computed, raw
        return None
    if platform in ("wechat_moments", "wechat", "wechat_official"):
        if label == "day_before":
            return None  # 微信允许 今天/昨天 HH:MM，不含 前天 HH:MM
        if not _wechat_official_caption(ext):
            return None
        ws, q_end = _quarter_tail_window(today, 2)
        if ws <= today <= q_end:
            return today, raw
    return None


def _reason_text(status: str, msg: str) -> str:
    if status == "nodate":
        return "未识别到日期或当天事件"
    if status == "event_mismatch":
        return "事件日期非今天"
    if status == "date_rejected":
        return "日期不符合当前季度"
    if status == "timeout":
        return "识别超时"
    if msg.startswith("deepseek: timeout"):
        return "识别超时"
    if msg.startswith("download:"):
        return "图片下载失败"
    return "识别异常"


def _build_summary(total: int, failed_items: list[tuple[int, str]]) -> str:
    """未通过时按图片逐行列出原因（带序号）；全部通过返回固定文案。"""
    if total <= 0:
        return "未收到图片"
    if not failed_items:
        return "图片日期校验通过"
    service_reasons = {"识别超时", "图片下载失败", "识别异常"}
    all_service = all((r or "").strip() in service_reasons for _, r in failed_items)
    lines = ["图片日期校验未通过："]
    for idx, reason in failed_items:
        lines.append(f"第{idx}张，{(reason or '').strip()}；")
    lines.append("请稍后重试" if all_service else "请删除未通过的图片后重试")
    return "\n".join(lines)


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
    cached = await vision_cache.get(key)

    owned_lock = False
    local_future: asyncio.Future | None = None
    if cached is None:
        # ① 进程内单飞：同 worker 并发的同 key 请求等待首个抽取值
        inflight = _inflight_extracts.get(key)
        if inflight is not None and not inflight.done():
            cached = await _await_inflight(inflight, deadline)
            if cached is None:
                cached = await vision_cache.get(key)
        # ② 跨 worker 单飞：其他 worker 持锁抽同一张图时等它写缓存
        if cached is None:
            owned_lock = await vision_cache.try_lock(key, ttl=_VISION_LOCK_TTL)
            if not owned_lock:
                cached = await _wait_vision_result(key, deadline)
                if cached is None:
                    # 持有者失败/超时已释放锁，或等待超时：再抢一次；抢不到也自己兜底处理
                    owned_lock = await vision_cache.try_lock(key, ttl=_VISION_LOCK_TTL)
        # 抢到锁后再查一次缓存（double-check）：避免与刚好完成的同 key 请求重复抽取
        if cached is None and owned_lock:
            cached = await vision_cache.get(key)
            if cached is not None:
                await vision_cache.release_lock(key)
                owned_lock = False
        if cached is None:
            local_future = asyncio.get_running_loop().create_future()
            _inflight_extracts[key] = local_future

    if cached is not None:
        ext = VisionExtraction.from_dict(cached)
    else:
        try:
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
                msg = f"deepseek: {e}"
                if isinstance(e, DeepSeekError) and str(e).startswith("timeout"):
                    return index, "error", "", "", msg, "识别超时", ""
                return index, "error", "", "", msg, "识别失败", ""
            payload = ext.to_dict()
            await vision_cache.set(key, payload)
            cached = payload
        finally:
            if local_future is not None:
                if not local_future.done():
                    local_future.set_result(cached)
                if _inflight_extracts.get(key) is local_future:
                    _inflight_extracts.pop(key, None)
            if owned_lock:
                await vision_cache.release_lock(key)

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
    # 抖音/快手纠偏：只认 ui_markers 的 UI 专属标记（不扫正文/海报文字，避免"更多/公开/抢首评"等普通词误纠）
    platform = _correct_ks_dy_platform(platform, ext.ui_markers)
    # 微博纠偏：模型把微博误判为 qzone / None 时，凭 markers（来自+转发/阅读/推广）纠正
    platform = _correct_weibo_platform(platform, ext.ui_markers)
    if platform is None and not official_share and combined:
        platform = detect_platform(combined)

    # 微信/企业微信朋友圈详情页准入（正向证据 + 查看器特征）：
    # 详情页必须有「详情」页头 或 底部评论输入区（含分享卡片底部“评论”占位）；
    # 出现底部「详情 >」跳转按钮（viewer_btn），或平台为朋友圈且无详情证据，
    # 或平台未判定但 markers 出现查看器顶栏时间标题（viewer_title）→ 拒绝；
    # 公众号文章页（wechat_official）不套此门。列表页无详情证据同样在此被拒。
    detail_title, viewer_btn, comment_box, viewer_title = _wechat_page_flags(ext)
    is_wechat_moment = platform in ("wechat_moments", "wechat")
    no_detail_evidence = not (detail_title or comment_box)
    if viewer_btn or (
        no_detail_evidence and (is_wechat_moment or (platform is None and viewer_title))
    ):
        logger.info(
            "image=%d wechat_page_reject detail_title=%s viewer_btn=%s comment_box=%s viewer_title=%s markers=%s",
            index, detail_title, viewer_btn, comment_box, viewer_title, _fmt_ui_markers(ext.ui_markers),
        )
        return index, "nodate", "", "", "", "请进入微信朋友圈「详情」页截图（当前为图片预览页或非详情页）", ""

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

    post_hit = _post_date_hit(ext, today, platform)
    today_iso = today.isoformat()

    # 季度末窗口例外（仅公众号分享，相对日期显示）：QQ空间最后 3 天 / 微信最后 2 天
    if post_hit is None:
        tail_pass = _quarter_tail_relative_pass(platform, ext, today)
        if tail_pass is not None:
            pass_date, pass_text = tail_pass
            logger.info(
                "image=%d quarter_tail_pass platform=%s date=%s text=%r",
                index, platform, pass_date.isoformat(), pass_text,
            )
            return index, "ok", pass_date.isoformat(), pass_text, "", "", ""

    # 微信/企微朋友圈详情页准入：仅拦截列表页相对时间（刚刚/X分钟前/X小时前）；
    # 详情页「今天/昨天/前天 HH:MM」或纯时分不在此拦，交给事件/季度规则给出正确原因
    # （例：昨天发的「平安夜」海报 → 事件路径提示「平安夜（12-24）非今天，今天 12-25，提交时间已过，无法提交」）
    if (
        platform in ("wechat_moments", "wechat")
        and not official_share
        and ext.relative_time_text
        and not _relative_text_is_day_or_time(ext.relative_time_text, today)
    ):
        return index, "nodate", "", "", "", "请进入朋友圈详情页截图（相对时间无效）", ""

    if event_hits and not official_share:
        if platform in ("weibo", "kuaishou"):
            # 有页面日期的平台：页面发布日期必须等于今天（与海报事件日期一致）
            if post_hit is None:
                return index, "nodate", "", "", "", "未识别到平台发布日期（须显示明确日期）", ""
            if post_hit.normalized != today_iso:
                suffix = (
                    "提交时间已过，无法提交"
                    if post_hit.normalized < today_iso
                    else "尚未到当天，无法提交"
                )
                detail = (
                    f"页面发布日期（{post_hit.normalized[5:]}）非今天，"
                    f"今天 {today_iso[5:]}，{suffix}"
                )
                return index, "date_rejected", post_hit.normalized, post_hit.raw, "", detail, ""
        bad = [h for h in event_hits if h.date != today_iso]
        if bad:
            bad_names = "、".join(f"{h.name}（{h.date[5:]}）" for h in bad)
            bad_desc = "、".join(f"{h.name}（{h.date[5:]}）非今天" for h in bad)
            if all(h.date < today_iso for h in bad):
                suffix = "提交时间已过，无法提交"
            elif all(h.date > today_iso for h in bad):
                suffix = "尚未到当天，无法提交"
            else:
                suffix = "提交时间已过，无法提交"
            return (
                index,
                "event_mismatch",
                "",
                "",
                f"event:{bad_names}|today:{today_iso}",
                f"{bad_desc}，今天 {today_iso[5:]}，{suffix}",
                ",".join(h.name for h in bad),
            )
        good = event_hits[0]
        return index, "ok", good.date, good.alias, "", "", good.name

    # 普通图片（含服务号/公众号/分享卡片）：按页面发布日期走季度规则
    if post_hit is None:
        # 季度最后一天 + 页面有时分信号（当天发布）→ 次日跨季度无法通过 → 当天直接放行
        _start, q_end = quarter_bounds(today)
        has_time_signal = bool(
            _TIME_SIGNAL_RE.search(ext.post_date_text or "")
            or _TIME_SIGNAL_RE.search(ext.relative_time_text or "")
        )
        if today == q_end and has_time_signal:
            return index, "ok", today_iso, ext.post_date_text or "", "", "", ""
        if platform in _PAGE_DATE_PLATFORMS:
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
    return await _check_one_deepseek(index, url, today, deadline)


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
    failed_items: list[tuple[int, str]] = []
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
            failed_items.append((idx, "识别超时"))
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
            failed_items.append((idx, detail))
        elif status == "event_mismatch":
            missed.append(idx)
            items.append({"i": idx, "r": "未通过", "e": event_name, "msg": detail})
            failed_items.append((idx, detail))
        elif status in ("date_rejected", "link_only"):
            missed.append(idx)
            items.append({"i": idx, "r": "未通过", "msg": detail})
            failed_items.append((idx, detail))
        else:
            missed.append(idx)
            has_error = True
            items.append({"i": idx, "r": "异常", "msg": (msg or "")[:160]})
            failed_items.append((idx, _reason_text(status, msg or "")))

    pass_count = len(passed)
    fail_count = len(missed)
    summary = _build_summary(total, failed_items)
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
        ",".join(map(str, passed)) or "-", ",".join(map(str, missed)) or "-", elapsed,
        summary.replace("\n", " | "),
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
