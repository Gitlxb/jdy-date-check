"""平台日期选择与季度校验。

平台截图（微博/公众号/朋友圈/抖音/小红书）的“发布时间”位于固定 UI 区域；
海报正文里的历史日期不能作为发布时间的兜底。日期候选来自 OCR 文本块 bbox。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from .date_rule import DateHit, extract_first
from .ocr import TextBlock

_TIME_RE = re.compile(r"(?:[01]?\d|2[0-3])\s*[:：]\s*[0-5]\d")
_RELATIVE_RE = re.compile(r"(?:刚刚|分钟前|小时前|天前|昨天|前天)")
_SPACE_RE = re.compile(r"\s+")
_YEAR_RE = re.compile(r"(?<!\d)(20\d{2})(?!\d)")
_BARE_MD_RE = re.compile(r"(?<![\d])(\d{1,2})\s*[/.\-]\s*(\d{1,2})(?![\d])")


@dataclass(frozen=True)
class DateCandidate:
    hit: DateHit
    x0: float
    y0: float
    x1: float
    y1: float
    block_text: str
    has_time: bool
    localized: bool = True


def _compact(text: str) -> str:
    return _SPACE_RE.sub("", text or "")


def detect_platform(text: str) -> str | None:
    """按 UI 文案识别平台；无法识别返回 None（视为独立图片/海报）。

    注意：微信/企业微信/朋友圈的强标志优先于“抖音”二字，
    否则 iOS 顶部“返回抖音”等状态栏文字会把企业微信详情误判成抖音。
    """
    s = _compact(text)
    if not s:
        return None
    # QQ空间优先：评论框"说点什么吧"或"来源：<手机型号>"+详情页
    # （"空间状态为私密"为可选，公开时无此字样，故不作为必要特征）
    if "说点什么吧" in s or ("来源" in s and "详情" in s):
        return "qzone"
    # 微信/企业微信/朋友圈强标志优先
    if "朋友圈" in s:
        return "wechat"
    if "发表评论" in s and "微博" not in s:
        return "wechat"
    if "企业微信" in s:
        return "wechat"
    if "服务号" in s and ("详情" in s or "发表评论" in s or "朋友圈" in s or "公众号" in s):
        return "wechat"
    if "详情" in s and "评论" in s and "发送" in s:
        return "wechat"
    if "详情" in s and ("公众号" in s or "服务号" in s or "发表评论" in s):
        return "wechat"
    # 微博
    if "微博正文" in s or ("微博" in s and ("转发" in s or "评论" in s or "赞" in s)):
        return "weibo"
    # 快手（"抢首评"为快手独有）
    if "快手" in s or "抢首评" in s:
        return "kuaishou"
    # 小红书
    if "小红书" in s or "公开可见" in s or "留下你的想法" in s or "编辑和权限设置" in s or "说点什么" in s:
        return "xiaohongshu"
    # 抖音放后：避免状态栏/分享来源的"抖音"误判；需有发布时间或底部行为词
    if "抖音" in s and (
        "发布时间" in s or "点赞" in s or "分享" in s or "抖音号" in s
    ):
        return "douyin"
    if "发布时间" in s and ("点赞" in s or "评论" in s or "分享" in s):
        return "douyin"
    if _RELATIVE_RE.search(s):
        return "relative"
    return None


def platform_label(platform: str | None) -> str:
    return {
        "weibo": "微博",
        "wechat": "微信/公众号/朋友圈",
        "douyin": "抖音",
        "xiaohongshu": "小红书",
        "relative": "平台",
        None: "图片",
    }.get(platform, "图片")


def collect_candidates(blocks: list[TextBlock] | tuple[TextBlock, ...], today: date) -> list[DateCandidate]:
    out: list[DateCandidate] = []
    for b in blocks:
        hit = extract_first(b.text, today=today)
        if hit is None:
            continue
        out.append(
            DateCandidate(
                hit=hit,
                x0=b.x0,
                y0=b.y0,
                x1=b.x1,
                y1=b.y1,
                block_text=b.text,
                has_time=bool(_TIME_RE.search(b.text)),
            )
        )
    if not out and blocks:
        joined = "\n".join(b.text for b in blocks)
        hit = extract_first(joined, today=today)
        if hit is not None:
            out.append(
                DateCandidate(
                    hit=hit,
                    x0=0.0,
                    y0=0.0,
                    x1=0.0,
                    y1=0.0,
                    block_text=joined,
                    has_time=bool(_TIME_RE.search(joined)),
                    localized=False,
                )
            )
    return out


def _score(c: DateCandidate, platform: str | None, width: int, height: int) -> float:
    if width <= 0 or height <= 0:
        return 0.0
    w = float(width)
    h = float(height)
    cx = (c.x0 + c.x1) / 2.0
    cy = (c.y0 + c.y1) / 2.0
    text_compact = _compact(c.block_text)

    if platform == "weibo":
        if not c.has_time or not c.localized:
            return 0.0
        if c.y1 <= 0.36 * h and c.x0 <= 0.75 * w:
            return 100.0 if cx <= 0.6 * w else 85.0
        return 0.0

    if platform == "douyin":
        if not c.has_time or not c.localized:
            return 0.0
        bottom_left = cx <= 0.60 * w and c.y0 >= 0.58 * h
        near_bottom_left = c.x0 <= 0.45 * w and cy >= 0.65 * h
        if not (bottom_left or near_bottom_left):
            return 0.0
        return 100.0 + (20.0 if "发布时间" in text_compact else 0.0)

    if platform == "xiaohongshu":
        if not c.has_time or not c.localized:
            return 0.0
        if c.y0 >= 0.55 * h and cx <= 0.70 * w:
            return 95.0
        return 0.0

    if platform == "kuaishou":
        if not c.has_time or not c.localized:
            return 0.0
        if cx <= 0.60 * w and c.y0 >= 0.55 * h:
            return 100.0
        return 0.0

    if platform == "qzone":
        if not c.has_time or not c.localized:
            return 0.0
        if cx <= 0.60 * w and c.y0 >= 0.55 * h:
            return 90.0
        return 0.0

    if platform == "wechat":
        if not c.has_time or not c.localized:
            return 0.0
        # 公众号：顶部信息区；朋友圈：图片下方左侧时间
        if c.y1 <= 0.35 * h and c.x0 <= 0.65 * w:
            return 100.0
        if c.x0 <= 0.35 * w and c.y0 >= 0.30 * h:
            return 80.0
        return 0.0

    if platform == "relative":
        return 0.0

    # 无平台 UI：独立图片/海报，优先顶部、带时间的日期
    score = 45.0 if c.has_time else 20.0
    if c.localized:
        if c.y1 <= 0.30 * h:
            score += 25.0
        if 0.25 * w < cx < 0.75 * w and 0.25 * h < cy < 0.80 * h:
            score -= 15.0
    else:
        score -= 10.0
    return score


def select_date(
    candidates: list[DateCandidate],
    width: int,
    height: int,
    platform: str | None,
) -> DateCandidate | None:
    if not candidates:
        return None
    scored = [(c, _score(c, platform, width, height)) for c in candidates]
    if platform is not None:
        valid = [(c, s) for c, s in scored if s > 0]
    else:
        valid = scored
    if not valid:
        return None
    # 同分时优先顶部候选，顺序稳定
    return max(valid, key=lambda item: (item[1], -item[0].y0, -item[0].x0))[0]


def _has_official_marker(text: str) -> bool:
    s = _compact(text)
    return "服务号" in s or "公众号" in s


def is_official_share(
    blocks: list[TextBlock] | tuple[TextBlock, ...],
    selected: DateCandidate | None,
    platform: str | None,
    width: int,
) -> bool:
    """朋友圈/微信详情：日期后方同一行出现“服务号/公众号”即视为官方账号分享。

    只检查选中日期块本身及同一行右侧相邻块，不做全文搜索，避免正文提到
    “公众号”被误豁免。
    """
    if platform != "wechat" or selected is None or not selected.localized:
        return False
    if _has_official_marker(selected.block_text):
        return True
    cand_h = max(1.0, selected.y1 - selected.y0)
    for b in blocks:
        if (
            abs(b.x0 - selected.x0) < 1.0
            and abs(b.y0 - selected.y0) < 1.0
            and abs(b.x1 - selected.x1) < 1.0
            and b.text == selected.block_text
        ):
            continue
        bh = max(1.0, b.y1 - b.y0)
        overlap = min(selected.y1, b.y1) - max(selected.y0, b.y0)
        if overlap <= 0.35 * min(cand_h, bh):
            continue
        if b.x0 < selected.x1 - 0.02 * max(1, width):
            continue
        if b.x0 - selected.x1 > 0.55 * max(1, width):
            continue
        if _has_official_marker(b.text):
            return True
    return False


def quarter_bounds(today: date) -> tuple[date, date]:
    q = (today.month - 1) // 3
    start = date(today.year, q * 3 + 1, 1)
    if q == 3:
        end = date(today.year, 12, 31)
    else:
        end = date(today.year, (q + 1) * 3 + 1, 1) - timedelta(days=1)
    return start, end


def check_quarter(day: date, today: date) -> tuple[bool, str]:
    start, end = quarter_bounds(today)
    if day < start:
        return False, f"日期 {day.isoformat()} 不在当前季度（{start.isoformat()} 至 {end.isoformat()}）"
    if day > today:
        return False, f"日期 {day.isoformat()} 晚于今天（{today.isoformat()}）"
    return True, ""


def infer_year_bare_dates(text: str) -> list[date]:
    """从“2026” + “12/07”这类分离文本组合出候选日期（不要求 24节气 字样）。

    仅用于“该日期恰好是 24 节气日”的兜底，不作为普通日期参与季度校验。
    """
    if not text:
        return []
    years = {int(y) for y in _YEAR_RE.findall(text)}
    mds = {(int(m), int(d)) for m, d in _BARE_MD_RE.findall(text)}
    out: set[date] = set()
    for y in years:
        for m, d in mds:
            try:
                out.add(date(y, m, d))
            except ValueError:
                continue
    return sorted(out)

def is_share_card(
    blocks: list[TextBlock] | tuple[TextBlock, ...],
    selected: DateCandidate | None,
    width: int,
    height: int,
) -> bool:
    """朋友圈/详情页里的“公众号文章分享卡片”版式判定（无“服务号/公众号”字样时）。

    版式特征：顶部有“详情”；卡片标题块整体缩进到缩略图右侧（x0>=0.30W 且 x1>=0.80W），
    位于发布日期块上方；普通朋友圈文案从左侧对齐（x0≈0.16~0.20W）不会被误判。
    """
    if selected is None or not getattr(selected, "localized", False) or width <= 0 or height <= 0:
        return False
    texts = "".join((b.text or "") for b in blocks)
    if "详情" not in _compact(texts):
        return False
    date_y0 = selected.y0
    for b in blocks:
        if b.y0 < 0.10 * height or b.y1 > date_y0 + 1.0:
            continue
        if b.x0 >= 0.30 * width and b.x1 >= 0.80 * width and len((b.text or "").strip()) >= 8:
            return True
    return False

