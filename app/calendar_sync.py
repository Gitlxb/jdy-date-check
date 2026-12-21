"""多源在线日历同步器。

只在“当前年份缺失 / 当前年份日历不完整 / 显式开启刷新周期”时联网，
不做每日定时轮询。同步结果写入 data/calendar_cache.json，并更新内存中的
event_rule 日历；联网失败时保留上一次成功数据。
"""
from __future__ import annotations

import copy
import gzip
import html
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.request import Request, urlopen

logger = logging.getLogger("datecheck.calendar")

ROOT = Path(__file__).resolve().parents[1]
SEED_PATH = ROOT / "event_calendar.json"
CACHE_PATH = ROOT / "data" / "calendar_cache.json"

HKO_URL = "https://www.hko.gov.hk/tc/gts/time/calendar/text/files/T{year}c.txt"
BMCX_URL = "https://wannianrili.bmcx.com/jieri/"
_EXCLUDED_EVENTS = frozenset({"世界儿童日"})

# 需要发宣传图的事件白名单（业务固定清单，仅事件名、不含日期）。
# bmcx 同步会拉 300+ 条，这里只保留白名单内的 84 个事件，其余杂项不写入日历。
# 白名单内事件的当年日期由 bmcx 自动获取，每年无需手动维护。
RECOGNIZED_EVENTS: frozenset[str] = frozenset({
    "七七事变", "元旦", "小寒", "中国人民警察节", "大寒", "腊八节", "尾牙",
    "立春", "北方小年", "祭灶节", "南方小年", "情人节", "除夕", "春节", "雨水",
    "人日节", "元宵节", "惊蛰", "妇女节", "植树节", "消费者权益日", "春分", "龙抬头",
    "愚人节", "清明", "上巳节", "谷雨", "世界地球日", "世界读书日", "劳动节", "青年节",
    "立夏", "母亲节", "护士节", "小满", "芒种", "世界环境日", "端午节", "夏至", "父亲节",
    "国际禁毒日", "香港回归纪念日", "建党节", "小暑", "七·七事变", "大暑", "入伏", "中伏",
    "末伏", "建军节", "立秋", "日本投降日", "七夕情人节", "处暑", "中元节", "抗日战争胜利纪念日",
    "白露", "教师节", "九·一八事变纪念日", "秋分", "丰收节", "中秋节", "烈士纪念日", "国庆节",
    "寒露", "辛亥革命纪念日", "重阳节", "霜降", "抗美援朝纪念日", "台湾光复纪念日", "立冬",
    "中国记者日", "寒衣节", "小雪", "下元节", "感恩节", "大雪", "国家公祭日", "澳门回归日",
    "冬至", "平安夜", "圣诞节", "长津湖战役胜利日", "中国人力资源日",
})
MAX_BYTES = 2_000_000
RETRY_AFTER_FAILURE_SECONDS = 6 * 3600
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
_LOCK = threading.Lock()


class CalendarSyncError(Exception):
    pass


@dataclass(frozen=True)
class ExtraSource:
    name: str
    attempts: tuple[tuple[str, re.Pattern[str]], ...]


# 非官方/主流万年历未收录的纪念日，通过在线词条/报道页解析日期。
# 只维护“去哪里查”，不维护年度日期；日期每次从页面内容提取。
EXTRA_SOURCES: tuple[ExtraSource, ...] = (
    ExtraSource(
        name="长津湖战役胜利纪念日",
        attempts=(
            (
                "https://www.thepaper.cn/newsDetail_forward_25786766",
                re.compile(r"1950年(?P<month>\d{1,2})月(?P<day>\d{1,2})日[^<]{0,40}?长津湖战役胜利"),
            ),
        ),
    ),
    ExtraSource(
        name="七七事变",
        attempts=(
            (
                "https://www.people.com.cn/n1/2020/0707/c32306-31774492.html",
                re.compile(r"人民网北京(?P<month>\d{1,2})月(?P<day>\d{1,2})日电"),
            ),
        ),
    ),
    ExtraSource(
        name="中国人力资源日",
        attempts=(
            (
                "https://baike.so.com/doc/9872846.html",
                re.compile(r"(?P<month>8)月(?P<day>18)日.{0,12}?中国人力资源日"),
            ),
            (
                "http://lgj.bjhd.gov.cn/qcsh/xxyd/202406/t20240603_4655513.htm",
                re.compile(r"(?P<month>8)月(?P<day>18)日.{0,12}?中国人力资源日"),
            ),
        ),
    ),
)

_TERM_MAP = {
    "小寒": "小寒",
    "大寒": "大寒",
    "立春": "立春",
    "雨水": "雨水",
    "驚蟄": "惊蛰",
    "春分": "春分",
    "清明": "清明",
    "穀雨": "谷雨",
    "立夏": "立夏",
    "小滿": "小满",
    "芒種": "芒种",
    "夏至": "夏至",
    "小暑": "小暑",
    "大暑": "大暑",
    "立秋": "立秋",
    "處暑": "处暑",
    "白露": "白露",
    "秋分": "秋分",
    "寒露": "寒露",
    "霜降": "霜降",
    "立冬": "立冬",
    "小雪": "小雪",
    "大雪": "大雪",
    "冬至": "冬至",
}
_LUNAR_MONTHS = (
    "正月",
    "二月",
    "三月",
    "四月",
    "五月",
    "六月",
    "七月",
    "八月",
    "九月",
    "十月",
    "十一月",
    "十二月",
)
_DAY_RE = re.compile(r"^\s*(\d{4})年(\d{1,2})月(\d{1,2})日\s+(.*)$")
_BMCX_ITEM_RE = re.compile(
    r'<li><a href="([^"]+)"[^>]*>(?:<span[^>]*>)?([^<]+)(?:</span>)?</a>'
    r"\s*（公历(\d{1,2})月(\d{1,2})日",
    re.S,
)
_TITLE_YEAR_RE = re.compile(r"<title>.*?(\d{4})年节日大全", re.S)


def _decode(raw: bytes, content_type: str) -> str:
    candidates: list[str] = []
    m = re.search(r"charset=([\w-]+)", content_type or "", re.I)
    if m:
        enc = m.group(1).lower()
        candidates.append("gb18030" if enc in {"gb2312", "gbk", "gb18030"} else enc)
    candidates.extend(["utf-8", "gb18030"])
    for enc in candidates:
        try:
            text = raw.decode(enc)
            return text.lstrip("\ufeff")
        except (LookupError, UnicodeDecodeError):
            continue
    return raw.decode("utf-8", "replace")


def _http_get_text(url: str, timeout: float) -> str:
    headers = {
        "User-Agent": _USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9",
    }
    # 优先用 httpx（自带 certifi CA，避免 slim 镜像缺系统 CA）；本地缺依赖时回退 urllib。
    try:
        import httpx
    except Exception:  # noqa: BLE001
        httpx = None  # type: ignore[assignment]
    if httpx is not None:
        with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
            resp = client.get(url)
            resp.raise_for_status()
            raw = resp.content
            if len(raw) > MAX_BYTES:
                raise CalendarSyncError(f"response too large: {url}")
            return _decode(raw, resp.headers.get("content-type") or "")

    req = Request(url, headers=headers)
    with urlopen(req, timeout=timeout) as resp:
        raw = resp.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise CalendarSyncError(f"response too large: {url}")
        if (resp.headers.get("Content-Encoding") or "").lower() == "gzip":
            raw = gzip.decompress(raw)
        return _decode(raw, resp.headers.get("Content-Type") or "")


def _lunar_day(token: str) -> int | None:
    m = re.fullmatch(r"(初[一二三四五六七八九十]|十[一二三四五六七八九]|二十|廿[一二三四五六七八九]|三十)", token)
    if not m:
        return None
    s = m.group(1)
    if s.startswith("初"):
        return {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}[s[1]]
    if s.startswith("十"):
        return 11 + {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "七": 6, "八": 7, "九": 8}[s[1]]
    if s == "二十":
        return 20
    if s.startswith("廿"):
        return 21 + {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "七": 6, "八": 7, "九": 8}[s[1]]
    if s == "三十":
        return 30
    return None


def parse_hko(text: str, year: int) -> tuple[dict[str, str], dict[str, str]]:
    """解析香港天文台年度公历农历对照表，返回 (节气, 农历节日)。"""
    rows: list[tuple[date, str, str]] = []
    for line in text.splitlines():
        m = _DAY_RE.match(line)
        if not m:
            continue
        d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        parts = m.group(4).split()
        lunar = parts[0] if parts else ""
        term = parts[-1] if len(parts) >= 3 else ""
        rows.append((d, lunar, term))
    if not rows:
        raise CalendarSyncError("HKO calendar empty")

    solar: dict[str, str] = {}
    lunar_dates: dict[tuple[str, int], str] = {}
    cur_month: str | None = None
    for d, lunar, term in rows:
        if term in _TERM_MAP:
            solar[_TERM_MAP[term]] = d.isoformat()
        if lunar in _LUNAR_MONTHS or re.fullmatch(r"閏?[一二三四五六七八九十]+月", lunar):
            cur_month = lunar.replace("閏", "闰")
            lunar_dates[(cur_month, 1)] = d.isoformat()
        else:
            day = _lunar_day(lunar)
            if day and cur_month:
                lunar_dates[(cur_month, day)] = d.isoformat()

    if len(solar) != 24:
        raise CalendarSyncError(f"HKO solar terms incomplete: {len(solar)}/24")
    if ("正月", 1) not in lunar_dates:
        raise CalendarSyncError("HKO lunar new year not found")

    lunar_map = {
        "春节": lunar_dates[("正月", 1)],
        "元宵节": lunar_dates.get(("正月", 15)),
        "端午节": lunar_dates.get(("五月", 5)),
        "七夕": lunar_dates.get(("七月", 7)),
        "中元节": lunar_dates.get(("七月", 15)),
        "中秋节": lunar_dates.get(("八月", 15)),
        "重阳节": lunar_dates.get(("九月", 9)),
        "腊八节": lunar_dates.get(("十二月", 8)),
        "小年": lunar_dates.get(("十二月", 23)),
    }
    spring = date.fromisoformat(lunar_map["春节"])
    lunar_map["除夕"] = (spring - timedelta(days=1)).isoformat()
    missing = [k for k, v in lunar_map.items() if not v]
    if missing:
        raise CalendarSyncError(f"HKO lunar festivals incomplete: {missing}")
    return solar, {k: str(v) for k, v in lunar_map.items()}


def parse_bmcx(text: str, year: int) -> dict[str, str]:
    """解析便民查询网“全年节日大全”，返回 {事件名: YYYY-MM-DD}。"""
    tm = _TITLE_YEAR_RE.search(text)
    if not tm:
        raise CalendarSyncError("bmcx year title not found")
    title_year = int(tm.group(1))
    if title_year != year:
        raise CalendarSyncError(f"bmcx year mismatch: page={title_year}, wanted={year}")

    events: dict[str, str] = {}
    for _href, raw_name, mm, dd in _BMCX_ITEM_RE.findall(text):
        name = html.unescape(raw_name).strip()
        if not name:
            continue
        try:
            d = date(year, int(mm), int(dd))
        except ValueError:
            continue
        events[name] = d.isoformat()
    if len(events) < 100:
        raise CalendarSyncError(f"bmcx events too few: {len(events)}")
    return events


def _fetch_hko(year: int, timeout: float) -> tuple[dict[str, str], dict[str, str]]:
    text = _http_get_text(HKO_URL.format(year=year), timeout)
    return parse_hko(text, year)


def _fetch_bmcx(year: int, timeout: float) -> dict[str, str]:
    text = _http_get_text(BMCX_URL, timeout)
    return parse_bmcx(text, year)


def _fetch_extra(src: ExtraSource, year: int, timeout: float) -> tuple[str, str, str]:
    errors: list[str] = []
    for url, pattern in src.attempts:
        try:
            text = _http_get_text(url, timeout)
            m = pattern.search(text)
            if not m:
                raise ValueError("date pattern not found")
            d = date(year, int(m.group("month")), int(m.group("day")))
            return src.name, d.isoformat(), url
        except Exception as e:  # noqa: BLE001
            errors.append(f"{url}: {e}")
    raise CalendarSyncError("; ".join(errors)[:400])


def _sanfu_from_solar(solar: dict) -> dict[str, str]:
    """按“夏至后第三个庚日入初伏、立秋后第一个庚日入末伏”计算三伏（2026-06-25 为庚日基准）。"""
    xz, lq = solar.get("夏至"), solar.get("立秋")
    if not xz or not lq:
        return {}
    try:
        xz_d, lq_d = date.fromisoformat(xz), date.fromisoformat(lq)
    except ValueError:
        return {}
    ref = date(2026, 6, 25)

    def next_geng(d: date) -> date:
        diff = (ref - d).days % 10
        return d + timedelta(days=diff if diff > 0 else 10)

    chufu = next_geng(xz_d) + timedelta(days=20)
    return {
        "初伏": chufu.isoformat(),
        "中伏": (chufu + timedelta(days=10)).isoformat(),
        "末伏": next_geng(lq_d).isoformat(),
    }


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _write_cache(store: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(CACHE_PATH)


def load_store() -> dict:
    """优先读运行时缓存，其次读镜像内 seed 快照。"""
    for path in (CACHE_PATH, SEED_PATH):
        try:
            if not path.exists():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("years"), dict):
                return data
        except Exception:  # noqa: BLE001
            logger.exception("load calendar failed path=%s", path)
    return {"schema_version": 2, "fixed_events": {}, "years": {}, "source_status": {}}


def _recent_attempt(store: dict, year: int) -> bool:
    meta = store.get("sync_meta", {}).get(str(year), {})
    try:
        ts = float(meta.get("attempted_at", 0))
    except (TypeError, ValueError):
        return False
    return (time.time() - ts) < RETRY_AFTER_FAILURE_SECONDS


def needs_sync(store: dict, year: int, refresh_days: int = 0) -> bool:
    yd = store.get("years", {}).get(str(year))
    if not isinstance(yd, dict) or not yd.get("solar_terms") or not yd.get("lunar_festivals"):
        return True
    events = yd.get("calendar_events")
    if not isinstance(events, dict) or len(events) < 50:
        return not _recent_attempt(store, year)
    if refresh_days > 0:
        updated = store.get("updated_years", {}).get(str(year))
        if not updated:
            return True
        try:
            age = datetime.now() - datetime.fromisoformat(updated)
            if age >= timedelta(days=refresh_days):
                return True
        except ValueError:
            return True
    return False


def sync_year(store: dict, year: int, timeout: float = 8.0) -> dict:
    """并发抓取 HKO + 万年历 + 补充事件源，合并进 store 并写缓存。"""
    with _LOCK:
        result = copy.deepcopy(store)
        result["schema_version"] = 2
        result.setdefault("fixed_events", {})
        result.setdefault("years", {})
        result.setdefault("source_status", {})
        result.setdefault("sync_meta", {})
        yd = result["years"].setdefault(str(year), {})
        status = result["source_status"]
        now_iso = _now_iso()
        ok_any = False

        jobs: list[tuple[str, str, object]] = [
            ("hko", "hko", None),
            ("bmcx", "bmcx", None),
            *[(f"extra:{src.name}", "extra", src) for src in EXTRA_SOURCES],
        ]
        with ThreadPoolExecutor(max_workers=min(6, len(jobs))) as pool:
            future_map = {}
            for key, kind, src in jobs:
                if kind == "hko":
                    future_map[pool.submit(_fetch_hko, year, timeout)] = (key, kind, src)
                elif kind == "bmcx":
                    future_map[pool.submit(_fetch_bmcx, year, timeout)] = (key, kind, src)
                else:
                    future_map[pool.submit(_fetch_extra, src, year, timeout)] = (key, kind, src)
            for fut in as_completed(future_map):
                key, kind, src = future_map[fut]
                try:
                    data = fut.result()
                    if kind == "hko":
                        solar, lunar = data
                        yd["solar_terms"] = solar
                        yd["lunar_festivals"] = lunar
                        status[key] = {
                            "status": "ok",
                            "year": year,
                            "updated_at": now_iso,
                            "solar_terms": len(solar),
                            "lunar_festivals": len(lunar),
                        }
                    elif kind == "bmcx":
                        events = {
                            k: v
                            for k, v in dict(data).items()
                            if k in RECOGNIZED_EVENTS and k not in _EXCLUDED_EVENTS
                        }
                        merged = dict(yd.get("calendar_events") or {})
                        merged.update(events)
                        yd["calendar_events"] = merged
                        status[key] = {
                            "status": "ok",
                            "year": year,
                            "updated_at": now_iso,
                            "events": len(events),
                        }
                    else:
                        name, d, url = data
                        if name in _EXCLUDED_EVENTS:
                            continue
                        merged = dict(yd.get("calendar_events") or {})
                        merged[name] = d
                        yd["calendar_events"] = merged
                        status[key] = {
                            "status": "ok",
                            "year": year,
                            "updated_at": now_iso,
                            "name": name,
                            "date": d,
                            "url": url,
                        }
                    ok_any = True
                except Exception as e:  # noqa: BLE001
                    status[key] = {
                        "status": "error",
                        "year": year,
                        "updated_at": now_iso,
                        "error": str(e)[:240],
                    }
                    logger.warning("calendar source failed source=%s year=%s err=%s", key, year, e)

        # 三伏（节气+庚日推算）并入 calendar_events，随缓存一起持久化
        sanfu = _sanfu_from_solar(yd.get("solar_terms") or {})
        if sanfu:
            merged = dict(yd.get("calendar_events") or {})
            merged.update(sanfu)
            yd["calendar_events"] = merged

        result["sync_meta"][str(year)] = {
            "attempted_at": time.time(),
            "attempted_at_iso": now_iso,
        }
        if ok_any:
            result["generated_at"] = now_iso
            result.setdefault("updated_years", {})[str(year)] = now_iso
        _write_cache(result)
        return result


def ensure_year(
    store: dict,
    year: int,
    timeout: float = 8.0,
    refresh_days: int = 0,
) -> dict:
    """按需同步：年数据齐全且未开启刷新周期时不发任何网络请求。"""
    if not needs_sync(store, year, refresh_days):
        return store
    return sync_year(store, year, timeout)
