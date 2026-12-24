"""事件词识别：基于可热更新的日历数据，把事件名解析成日期。

日期来源由 calendar_sync 在线同步；本模块只做别名归一与查询。
"""
from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

_SEED_PATH = Path(__file__).resolve().parents[1] / "event_calendar.json"
_LOCK = threading.RLock()


def _read_seed() -> dict:
    try:
        data = json.loads(_SEED_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("years"), dict):
            return data
    except Exception:  # noqa: BLE001
        pass
    return {"schema_version": 2, "fixed_events": {}, "years": {}}


_CALENDAR: dict = _read_seed()
_INDEX_CACHE: dict[tuple[int, int], list[tuple[str, str, str, str]]] = {}

# 业务明确不需要的日历事件（即使日历源/旧缓存里有也不参与匹配）
EXCLUDED_EVENT_NAMES: frozenset[str] = frozenset({"世界儿童日"})

# 归一化：去掉 OCR 常见空格和标点
_STRIP = str.maketrans("", "", " \t\r\n·•・.,，。、/-—_()（）[]【】:：")
# OCR 常见形近字（仅用于事件匹配，不改原文）
_CONFUSABLE = str.maketrans("曰", "日")
# 常见繁体字 → 简体（海报常用繁体书法字，如「澳門回歸」「國慶節」；仅用于事件匹配）
_TRAD_TO_SIMP = str.maketrans({
    "門": "门", "歸": "归", "國": "国", "慶": "庆", "節": "节", "際": "际", "勞": "劳",
    "動": "动", "兒": "儿", "師": "师", "護": "护", "樹": "树", "婦": "妇", "聖": "圣",
    "誕": "诞", "臘": "腊", "陽": "阳", "農": "农", "曆": "历", "紀": "纪", "戰": "战",
    "勝": "胜", "軍": "军", "黨": "党", "萬": "万", "歲": "岁", "團": "团", "圓": "圆",
    "夢": "梦", "華": "华", "龍": "龙", "豐": "丰", "雙": "双", "臺": "台", "灣": "湾",
    "東": "东", "學": "学", "醫": "医", "愛": "爱", "親": "亲", "電": "电", "視": "视",
    "記": "记", "說": "说", "語": "语", "讀": "读", "寫": "写", "開": "开", "關": "关",
    "問": "问", "間": "间", "風": "风", "雲": "云", "後": "后", "進": "进", "運": "运",
    "選": "选", "舉": "举", "義": "义", "禮": "礼", "壽": "寿", "財": "财", "貨": "货",
    "質": "质", "產": "产", "業": "业", "務": "务", "實": "实", "營": "营", "銷": "销",
    "員": "员", "隊": "队", "會": "会", "議": "议", "論": "论", "談": "谈", "講": "讲",
    "請": "请", "謝": "谢", "讓": "让", "變": "变", "遠": "远", "邊": "边", "達": "达",
    "過": "过", "還": "还", "這": "这", "為": "为", "無": "无", "時": "时", "漢": "汉",
    "滿": "满", "廣": "广", "廠": "厂", "應": "应", "該": "该", "將": "将", "專": "专",
    "對": "对", "導": "导", "帶": "带", "幫": "帮", "幾": "几", "機": "机", "構": "构",
    "標": "标", "樣": "样", "檢": "检", "驗": "验", "測": "测", "試": "试", "證": "证",
    "書": "书", "畫": "画", "圖": "图", "號": "号", "碼": "码", "線": "线", "網": "网",
    "絡": "络", "傳": "传", "體": "体", "統": "统", "總": "总", "結": "结", "規": "规",
    "則": "则", "條": "条", "車": "车", "馬": "马", "鳥": "鸟", "魚": "鱼", "蘭": "兰",
    "藥": "药",
})
_FUZZY_PATTERNS: dict[str, re.Pattern[str]] = {}

# 24 节气英文名（海报常同时印英文，中文艺术字漏识时可由英文命中）
_EN_SOLAR_ALIASES: dict[str, tuple[str, ...]] = {
    "小寒": ("Minor Cold",),
    "大寒": ("Major Cold",),
    "立春": ("Start of Spring",),
    "雨水": ("Rain Water",),
    "惊蛰": ("Awakening of Insects",),
    "春分": ("Spring Equinox",),
    "清明": ("Pure Brightness",),
    "谷雨": ("Grain Rain",),
    "立夏": ("Start of Summer",),
    "小满": ("Grain Buds",),
    "芒种": ("Grain in Ear",),
    "夏至": ("Summer Solstice",),
    "小暑": ("Minor Heat",),
    "大暑": ("Major Heat",),
    "立秋": ("Start of Autumn",),
    "处暑": ("End of Heat",),
    "白露": ("White Dew",),
    "秋分": ("Autumn Equinox",),
    "寒露": ("Cold Dew",),
    "霜降": ("Frost's Descent",),
    "立冬": ("Start of Winter",),
    "小雪": ("Minor Snow",),
    "大雪": ("Major Snow",),
    "冬至": ("Winter Solstice",),
}

# 节日/纪念日英文别名（海报常中英双语；中文艺术字漏识时由英文命中）
_EN_FESTIVAL_ALIASES: dict[str, tuple[str, ...]] = {
    "元旦": ("New Year's Day", "New Years Day"),
    "春节": ("Spring Festival", "Chinese New Year"),
    "元宵节": ("Lantern Festival",),
    "清明节": ("Qingming Festival", "Tomb-Sweeping Day", "Tomb Sweeping Day"),
    "端午节": ("Dragon Boat Festival",),
    "七夕": ("Qixi Festival", "Chinese Valentine's Day"),
    "七夕情人节": ("Qixi Festival", "Chinese Valentine's Day"),
    "中元节": ("Ghost Festival",),
    "中秋节": ("Mid-Autumn Festival", "Moon Festival"),
    "重阳节": ("Double Ninth Festival", "Double Ninth", "Chongyang Festival"),
    "腊八节": ("Laba Festival",),
    "除夕": ("New Year's Eve", "New Years Eve", "Chinese New Year's Eve"),
    "妇女节": ("Women's Day", "Womens Day", "International Women's Day"),
    "植树节": ("Arbor Day", "Tree Planting Day"),
    "青年节": ("Youth Day",),
    "劳动节": ("Labor Day", "Labour Day", "International Workers' Day", "May Day"),
    "护士节": ("Nurses Day", "Nurses' Day", "International Nurses Day"),
    "国际护士节": ("International Nurses Day", "Nurses Day"),
    "儿童节": ("Children's Day", "Childrens Day"),
    "建党节": ("CPC Founding Day", "Party's Birthday"),
    "建军节": ("Army Day",),
    "教师节": ("Teachers' Day", "Teachers Day"),
    "国庆节": ("National Day",),
    "平安夜": ("Christmas Eve",),
    "圣诞节": ("Christmas", "Christmas Day"),
    "国家公祭日": ("National Memorial Day", "Nanjing Massacre Memorial Day"),
    "七七事变": ("July 7 Incident", "Marco Polo Bridge Incident"),
    "日本无条件投降日": ("Victory over Japan Day", "V-J Day"),
    "抗战胜利纪念日": ("Victory Day",),
    "九一八事变纪念日": ("September 18 Incident",),
    "记者节": ("Journalists' Day", "Journalists Day", "Journalist Day"),
    "中国人力资源日": ("Human Resources Day", "HR Day"),
    "长津湖战役胜利纪念日": ("Battle of Chosin Reservoir",),
    "感恩节": ("Thanksgiving", "Thanksgiving Day", "Happy Thanksgiving"),
}

# 少量人工同义词（仅影响 OCR 文本匹配，不存年度日期）。
# 其余简称由 _derive_aliases 根据日历中的事件名自动生成。
ALIASES: dict[str, tuple[str, ...]] = {
    "元旦": ("元旦", "元旦节", "新年元旦"),
    "春节": ("春节", "农历新年"),
    "元宵节": ("元宵节", "元宵"),
    "清明节": ("清明节", "清明", "清明节气", "Qingming", "Qing Ming", "QING"),
    "端午节": ("端午节", "端午"),
    "七夕": ("七夕", "七夕节"),
    "七夕情人节": ("七夕情人节", "七夕节", "七夕"),
    "中元节": ("中元节", "中元"),
    "中秋节": ("中秋节", "中秋"),
    "重阳节": ("重阳节", "重阳"),
    "腊八节": ("腊八节", "腊八"),
    "小年": ("小年",),
    "北方小年": ("北方小年", "小年"),
    "南方小年": ("南方小年", "小年"),
    "除夕": ("除夕", "大年夜"),
    "妇女节": ("妇女节", "三八妇女节", "3·8妇女节", "国际劳动妇女节"),
    "植树节": ("植树节",),
    "青年节": ("青年节", "五四青年节"),
    "劳动节": ("劳动节", "五一劳动节", "五一国际劳动节"),
    "护士节": ("护士节", "国际护士节", "5·12护士节"),
    "国际护士节": ("国际护士节", "护士节", "国际护士日"),
    "儿童节": ("儿童节", "六一儿童节", "六一", "6.1儿童节", "61儿童节", "六1儿童节", "国际儿童节"),
    "建党节": ("建党节", "七一建党节", "中国共产党成立纪念日"),
    "七七事变": ("七七事变", "七七事变纪念日", "七七抗战纪念日", "卢沟桥事变"),
    "建军节": ("建军节", "八一建军节", "中国人民解放军建军纪念日"),
    "日本无条件投降日": ("日本无条件投降日", "日本投降日", "日本宣布无条件投降日", "日本宣布投降日"),
    "抗战胜利纪念日": ("抗战胜利纪念日", "抗战胜利日", "九三抗战胜利纪念日"),
    "中国人民抗日战争胜利纪念日": (
        "中国人民抗日战争胜利纪念日",
        "抗日战争胜利纪念日",
        "抗战胜利纪念日",
        "抗战胜利日",
        "九三抗战胜利纪念日",
    ),
    "教师节": ("教师节",),
    "九一八事变纪念日": ("九一八事变纪念日", "九一八事变", "九一八纪念日", "九一八"),
    "烈士纪念日": ("烈士纪念日",),
    "国庆节": ("国庆节", "国庆"),
    "抗美援朝纪念日": ("抗美援朝纪念日", "抗美援朝出国作战纪念日", "抗美援朝出国作战纪念"),
    "记者节": ("记者节", "中国记者节", "中国记者日", "记者日"),
    "中国记者日": ("中国记者日", "中国记者节", "记者节", "记者日"),
    "国家公祭日": ("国家公祭日", "南京大屠杀死难者国家公祭日", "公祭日"),
    "平安夜": ("平安夜",),
    "圣诞节": ("圣诞节", "圣诞"),
    "长津湖战役胜利纪念日": ("长津湖战役胜利纪念日", "长津湖战役胜利日", "长津湖战役胜利"),
    "西安事变纪念日": ("西安事变纪念日", "西安事变", "双十二事变"),
    "中国人力资源日": ("中国人力资源日", "818人力资源日", "人力资源日", "HR节"),
    "小寒": ("小寒", "小寒节气"),
    "大寒": ("大寒", "大寒节气"),
    "立春": ("立春", "立春节气"),
    "雨水": ("雨水", "雨水节气"),
    "惊蛰": ("惊蛰", "惊蛰节气"),
    "春分": ("春分", "春分节气"),
    "谷雨": ("谷雨", "谷雨节气"),
    "立夏": ("立夏", "立夏节气"),
    "小满": ("小满", "小满节气"),
    "芒种": ("芒种", "芒种节气"),
    "夏至": ("夏至", "夏至节气"),
    "小暑": ("小暑", "小暑节气"),
    "大暑": ("大暑", "大暑节气"),
    "立秋": ("立秋", "立秋节气"),
    "处暑": ("处暑", "处暑节气"),
    "白露": ("白露", "白露节气"),
    "秋分": ("秋分", "秋分节气"),
    "寒露": ("寒露", "寒露节气"),
    "霜降": ("霜降", "霜降节气"),
    "立冬": ("立冬", "立冬节气"),
    "小雪": ("小雪", "小雪节气"),
    "大雪": ("大雪", "大雪节气", "二十四节气大雪", "24节气大雪"),
    "冬至": ("冬至", "冬至节气"),
    # 三伏（日期由 _sanfu_dates 按节气+庚日推算，不依赖外部日历源）
    "初伏": ("初伏", "入伏", "头伏", "一伏", "初伏天"),
    "中伏": ("中伏", "二伏", "中伏天"),
    "末伏": ("末伏", "末伏天", "三伏末"),
    "清明": ("清明", "清明节气", "Qingming", "Qing Ming", "QING"),
    # 补充纪念日（固定公历，发宣传图需要）
    "澳门回归日": ("澳门回归日", "澳门回归", "澳门回归纪念日"),
    "香港回归纪念日": ("香港回归纪念日", "香港回归", "香港回归日"),
    "辛亥革命纪念日": ("辛亥革命纪念日", "辛亥革命"),
    "台湾光复纪念日": ("台湾光复纪念日", "台湾光复"),
}


@dataclass(frozen=True)
class EventHit:
    name: str
    date: str          # YYYY-MM-DD
    source: str        # fixed / solar_term / lunar / calendar
    alias: str


def update_calendar(store: dict) -> None:
    """热替换日历数据并清空索引缓存。"""
    global _CALENDAR
    if not isinstance(store, dict):
        return
    with _LOCK:
        _CALENDAR = store
        _INDEX_CACHE.clear()


def get_calendar() -> dict:
    with _LOCK:
        return _CALENDAR


def loaded_years() -> list[int]:
    cal = get_calendar()
    out: list[int] = []
    for y in cal.get("years", {}):
        try:
            out.append(int(y))
        except ValueError:
            continue
    return sorted(out)


_MIN_CALENDAR_EVENTS = 50


def year_ready(year: int) -> bool:
    """当年是否已具备节气、农历节日与完整在线固定事件表。"""
    yd = get_calendar().get("years", {}).get(str(year))
    events = yd.get("calendar_events") if isinstance(yd, dict) else None
    return (
        isinstance(yd, dict)
        and bool(yd.get("solar_terms"))
        and bool(yd.get("lunar_festivals"))
        and isinstance(events, dict)
        and len(events) >= _MIN_CALENDAR_EVENTS
    )


_ANNIV_RE = re.compile(r"[0-9零一二三四五六七八九十百]+周年")


def _norm(text: str) -> str:
    # 统一大写：英文别名（如 Major Snow）不区分大小写；去掉“93周年/80周年”等插入词
    s = (text or "").translate(_STRIP).translate(_CONFUSABLE).translate(_TRAD_TO_SIMP).upper()
    return _ANNIV_RE.sub("", s)


# 2026-06-25 为庚日（2026 夏至后第一个庚日），用于推算任意年份三伏
_GENG_REF = date(2026, 6, 25)


def _next_geng_after(d: date) -> date:
    diff = (_GENG_REF - d).days % 10
    days = diff if diff > 0 else 10
    return d + timedelta(days=days)


def _sanfu_dates(year: int) -> dict[str, str]:
    """按“夏至后第三个庚日入初伏、立秋后第一个庚日入末伏”计算当年三伏。"""
    cal = get_calendar()
    yd = cal.get("years", {}).get(str(year), {})
    solar = yd.get("solar_terms") or {}
    xz = solar.get("夏至")
    lq = solar.get("立秋")
    if not xz or not lq:
        # 回退：HKO 超时/无 solar_terms 时，从 calendar_events（bmcx 同步）取夏至/立秋
        ce = yd.get("calendar_events") or {}
        xz = xz or ce.get("夏至")
        lq = lq or ce.get("立秋")
    if not xz or not lq:
        return {}
    try:
        xz_d = date.fromisoformat(xz)
        lq_d = date.fromisoformat(lq)
    except ValueError:
        return {}
    first_geng = _next_geng_after(xz_d)
    chufu = first_geng + timedelta(days=20)  # 第一、二、三个庚日
    zhongfu = chufu + timedelta(days=10)
    mofu = _next_geng_after(lq_d)
    return {"初伏": chufu.isoformat(), "中伏": zhongfu.isoformat(), "末伏": mofu.isoformat()}


def _fuzzy_pattern(alias: str) -> re.Pattern[str]:
    """长别名（≥4 字）允许相邻字之间夹 0~1 个 OCR 噪声字符，兼容竖排拆字/串字。"""
    pat = _FUZZY_PATTERNS.get(alias)
    if pat is None:
        pat = re.compile(r".{0,1}".join(re.escape(c) for c in alias))
        _FUZZY_PATTERNS[alias] = pat
    return pat


def _year_events(year: int) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]]:
    cal = get_calendar()
    fixed = {
        name: f"{year:04d}-{md}"
        for name, md in cal.get("fixed_events", {}).items()
        if name not in EXCLUDED_EVENT_NAMES
    }
    yd = cal.get("years", {}).get(str(year), {})
    calendar_events = {
        k: v for k, v in (yd.get("calendar_events") or {}).items() if k not in EXCLUDED_EVENT_NAMES
    }
    # 三伏由节气+庚日推算并合并（旧缓存没有也会自动补齐）
    for name, iso in _sanfu_dates(year).items():
        calendar_events.setdefault(name, iso)
    return (
        fixed,
        dict(yd.get("solar_terms") or {}),
        dict(yd.get("lunar_festivals") or {}),
        calendar_events,
    )


def _event_map(year: int) -> dict[str, tuple[str, str]]:
    """事件名 -> (date, source)。同名时以更权威的来源为准。"""
    fixed, solar, lunar, calendar_events = _year_events(year)
    out: dict[str, tuple[str, str]] = {}
    for source, mapping in (
        ("calendar", calendar_events),
        ("lunar", lunar),
        ("solar_term", solar),
        ("fixed", fixed),
    ):
        for name, d in mapping.items():
            if isinstance(d, str) and d:
                out[name] = (d, source)
    return out


def _derive_aliases(name: str) -> list[str]:
    """从事件名自动生成常见简称，避免为每个事件手写别名。"""
    out = [name]
    if name.endswith("纪念日") and len(name) > 3:
        stem = name[:-3]
        out.extend([stem + "日", stem])
    if name.endswith("日") and len(name) >= 3:
        stem = name[:-1]
        out.extend([stem + "节", stem])
        for prefix in ("中国", "国际", "世界"):
            if name.startswith(prefix) and len(name) > len(prefix) + 1:
                short = name[len(prefix):]
                out.extend([short, short[:-1] + "节" if short.endswith("日") else short])
    if name.endswith("节") and len(name) >= 3:
        stem = name[:-1]
        out.extend([stem + "日", stem])
    return out


# 某些事件名自动派生出的别名过于宽泛（如“儿童节”→儿童/儿童日，会误伤“世界儿童日”等），手动剔除
_DERIVED_ALIAS_SKIP: dict[str, frozenset[str]] = {
    "儿童节": frozenset({"儿童", "儿童日"}),
}


def _aliases_for(name: str) -> list[str]:
    derived = _derive_aliases(name)
    skip = _DERIVED_ALIAS_SKIP.get(name)
    if skip:
        derived = [a for a in derived if a not in skip]
    aliases = (
        list(ALIASES.get(name, ()))
        + list(_EN_SOLAR_ALIASES.get(name, ()))
        + list(_EN_FESTIVAL_ALIASES.get(name, ()))
        + derived
    )
    out: list[str] = []
    seen: set[str] = set()
    for alias in aliases:
        a = _norm(alias)
        if len(a) < 2 or a in seen:
            continue
        if a in {"节日", "纪念日", "节气", "中国", "国际", "世界"}:
            continue
        seen.add(a)
        out.append(a)
    return out


def _index_for(year: int) -> list[tuple[str, str, str, str]]:
    cal = get_calendar()
    key = (id(cal), year)
    cached = _INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    entries: list[tuple[str, str, str, str]] = []
    for name, (d, source) in _event_map(year).items():
        for alias in _aliases_for(name):
            entries.append((alias, name, d, source))
    # 长别名优先，减少“大雪”覆盖“大雪节气”的歧义
    entries.sort(key=lambda x: -len(x[0]))
    _INDEX_CACHE[key] = entries
    return entries


def detect_events(text: str, *, today: date | None = None) -> list[EventHit]:
    """返回文本中命中的已知事件；未收录/当年日历缺失的事件会被忽略。"""
    if not text:
        return []
    ref = today or date.today()
    s = _norm(text)
    if not s:
        return []
    hits: dict[str, EventHit] = {}
    entries = _index_for(ref.year)
    # 长别名优先占用文本区间；短别名若落在已占用区间内则跳过，
    # 避免「圣诞节」的别名 CHRISTMAS 误命中「平安夜」的别名 CHRISTMAS EVE。
    occupied: list[tuple[int, int]] = []
    for alias, name, d, source in entries:
        if name in hits:
            continue
        start = s.find(alias)
        while start >= 0 and any(
            start < end and start + len(alias) > begin for begin, end in occupied
        ):
            start = s.find(alias, start + 1)
        if start < 0:
            continue
        occupied.append((start, start + len(alias)))
        hits[name] = EventHit(name, d, source, alias)
    if not hits:
        # 精确子串未命中：对 ≥4 字的别名做容忍 1 字间隔的模糊匹配
        for alias, name, d, source in entries:
            if len(alias) < 4 or name in hits:
                continue
            m = _fuzzy_pattern(alias).search(s)
            if m:
                hits[name] = EventHit(name, d, source, m.group(0))
    return sorted(hits.values(), key=lambda h: (h.date, h.name))


def has_event(text: str, *, today: date | None = None) -> bool:
    return bool(detect_events(text, today=today))


def solar_term_for_date(day: date) -> str | None:
    """若 day 是某个 24 节气日，返回节气名；否则 None。"""
    _fixed, solar, _lunar, _calendar_events = _year_events(day.year)
    iso = day.isoformat()
    for name, d in solar.items():
        if d == iso:
            return name
    return None


def events_for_date(day: date | None = None) -> tuple[str, ...]:
    ref = day or date.today()
    iso = ref.isoformat()
    fixed, solar, lunar, calendar_events = _year_events(ref.year)
    out: list[str] = []
    seen: set[str] = set()
    # 节气/农历/权威固定日优先展示，其他日历词条随后
    for mapping in (solar, lunar, fixed, calendar_events):
        for name, d in mapping.items():
            if d == iso and name not in seen:
                seen.add(name)
                out.append(name)
    return tuple(out)


def calendar_summary() -> dict[str, Any]:
    cal = get_calendar()
    return {
        "years": loaded_years(),
        "generated_at": cal.get("generated_at", ""),
        "source_status": cal.get("source_status", {}),
    }
