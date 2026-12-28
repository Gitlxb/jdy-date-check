"""日期识别规则：6 条白名单正则 + 日历合法性校验 + 归一化。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

# 全角数字/标点 + Unicode 横线（– — −）归一化为半角
_FULLWIDTH = str.maketrans("０１２３４５６７８９：．－–—−", "0123456789:.----")

# 合法时间片段：0:00 ~ 23:59
_TIME_TAIL = r"(?:[01]?[0-9]|2[0-3])\s*:\s*[0-5][0-9]"
# 日期结束边界：文本结束 / 非数字 / 紧跟合法时间（OCR 吞空格场景）
_DATE_END = r"(?=$|[^0-9]|" + _TIME_TAIL + r")"
# 分隔符：允许 1~2 个重复（OCR 偶发 26-12--7），两侧可有空白
_SEP = r"(?:\s*[-/.]\s*){1,2}"
_SEP_HM = r"(?:\s*[-/]\s*){1,2}"
_SEP_DOT = r"(?:\s*\.\s*){1,2}"


@dataclass(frozen=True)
class DateHit:
    normalized: str
    raw: str
    pattern: str


# 顺序即优先级：先完整年月日，再两位年，再无年；带时分的短格式放最后
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # 2026年12月13日 / 2026年11月26号
    ("ymd_cn", re.compile(r"([0-9]{4})\s*年\s*([0-9]{1,2})\s*月\s*([0-9]{1,2})\s*[日号]")),
    # 2026-11-26 / 2026--11-26 / 2026.11.26（其后可紧跟 11:05）
    ("ymd_sep", re.compile(r"(?<![0-9])([0-9]{4})" + _SEP + r"([0-9]{1,2})" + _SEP + r"([0-9]{1,2}?)" + _DATE_END)),
    # 26-12-13 / 26-12--7（微博两位年，20-39 → 2020-2039；其后可紧跟 10:53）
    ("yymd_sep", re.compile(r"(?<![0-9])([0-9]{2})" + _SEP_HM + r"([0-9]{1,2})" + _SEP_HM + r"([0-9]{1,2}?)" + _DATE_END)),
    # 11月26日（小红书，无年）
    ("md_cn", re.compile(r"([0-9]{1,2})\s*月\s*([0-9]{1,2})\s*[日号]")),
    # 12-13 10:53 / 12/13 10:53 / 12-1310:53（竖版，必须带时分）
    ("md_hm", re.compile(r"(?<![0-9])([0-9]{1,2})" + _SEP_HM + r"([0-9]{1,2}?)\s*([0-9]{1,2})\s*[:：]\s*([0-9]{2})(?![0-9])")),
    # 11.26 11:05 / 11.2611:05（抖音竖版水印，必须带时分）
    ("md_dot_hm", re.compile(r"(?<![0-9])([0-9]{1,2})" + _SEP_DOT + r"([0-9]{1,2}?)\s*([0-9]{1,2})\s*[:：]\s*([0-9]{2})(?![0-9])")),
    # 无年份、无时分的裸月日：10-1 / 10.1 / 10/1 / 01.01 / 1-1（微博/朋友圈常见，放最后）
    ("md_sep", re.compile(r"(?<![0-9])([0-9]{1,2})\s*[-/.]\s*([0-9]{1,2})(?![0-9])")),
]


def _valid(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _yearless(ref: date, mo: int, d: int) -> date | None:
    """无年份格式（11月26日 / 12-13 10:53）：取不晚于今天的最远一次（今年→去年）。"""
    for y in (ref.year, ref.year - 1):
        dt = _valid(y, mo, d)
        if dt is not None and dt <= ref:
            return dt
    return None


def extract_first(text: str, *, today: date | None = None) -> DateHit | None:
    """返回文本中第一个合法日期的命中；无命中返回 None。"""
    if not text:
        return None
    s = text.translate(_FULLWIDTH)
    ref = today or date.today()
    for name, pat in _PATTERNS:
        for m in pat.finditer(s):
            g = m.groups()
            if name in ("ymd_cn", "ymd_sep"):
                y, mo, d = int(g[0]), int(g[1]), int(g[2])
                if not (2000 <= y <= 2039):
                    continue
                dt = _valid(y, mo, d)
            elif name == "yymd_sep":
                yy, mo, d = int(g[0]), int(g[1]), int(g[2])
                if not (20 <= yy <= 39):
                    continue
                dt = _valid(2000 + yy, mo, d)
            elif name in ("md_hm", "md_dot_hm"):
                mo, d, hh, mm = int(g[0]), int(g[1]), int(g[2]), int(g[3])
                if not (0 <= hh <= 23 and 0 <= mm <= 59):
                    continue
                dt = _yearless(ref, mo, d)
            else:  # md_cn / md_sep
                mo, d = int(g[0]), int(g[1])
                dt = _yearless(ref, mo, d)
            if dt is None:
                continue
            return DateHit(dt.isoformat(), m.group(0).strip(), name)
    return None


def has_date(text: str, *, today: date | None = None) -> bool:
    return extract_first(text, today=today) is not None
