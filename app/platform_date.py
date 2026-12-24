"""平台识别与季度校验（deepseek 模式使用）。

detect_platform 按页面文案识别平台；check_quarter / quarter_bounds 做季度校验；
infer_year_bare_dates 用于 24 节气兜底。
"""
from __future__ import annotations

import re
from datetime import date, timedelta

_RELATIVE_RE = re.compile(r"(?:刚刚|分钟前|小时前|天前|昨天|前天)")
_SPACE_RE = re.compile(r"\s+")
_YEAR_RE = re.compile(r"(?<!\d)(20\d{2})(?!\d)")
_BARE_MD_RE = re.compile(r"(?<![\d])(\d{1,2})\s*[/.\-]\s*(\d{1,2})(?![\d])")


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
