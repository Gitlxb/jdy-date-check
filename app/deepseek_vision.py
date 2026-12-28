"""DeepSeek 视觉模型（deepseek-flash）图片信息抽取客户端。

只负责把截图（含文案 + 内嵌海报）抽取为结构化信息：
平台、是否公众号/服务号分享、页面发布日期原文、文案、海报文字、可见事件词。
不做通过/不通过判断——规则判定仍由 main.py + event_rule/platform_date 完成。
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from .ocr import detect_poster_bbox

logger = logging.getLogger("datecheck.deepseek")


class DeepSeekError(Exception):
    pass


SYSTEM_PROMPT = """你是图片信息抽取器，只负责把图片中的文字与事件信息抽取成 JSON，绝对不要判断“通过/不通过”，也不要根据日期或常识反推事件。
你会收到一张完整截图/原图（图1），有时还会收到图1中内嵌海报的放大裁剪（图2）。必须同时阅读页面文案和海报/图片里的文字，包括书法艺术字、竖排字、英文、小字。
只输出一个 JSON 对象，不要 markdown 代码块，不要解释。字段如下：
{
  "platform": "wechat_moments|wechat_official|weibo|xiaohongshu|douyin|kuaishou|qzone|other|unknown",
  "is_official_share": true/false,
  "post_date_text": "页面显示的发布日期原文（含省略年份的月日），如 2026年07月07日 22:31 / 12月17日 15:11 / 26-11-26 14:53 / 2026-12-20 18:55 / 10-1；没有则 null",
  "relative_time_text": "页面仅显示相对时间时的原文，如 1分钟前 / 刚刚 / 2分钟前；没有则 null",
  "caption_text": "页面正文/文案原文（不含海报内文字）",
  "poster_text": "海报/图片内所有可辨认文字（含艺术字、英文、竖排、小字）",
  "events": [{"name": "事件名称", "evidence": "图中可见的事件原文", "source": "caption|poster"}],
  "link_icon_present": true/false,
  "ui_markers": [{"kind": "icon|emoji|symbol|text|button", "text": "可见文字或图标简述", "role": "link_marker|share_card|detail|action|other"}]
}
规则：
1) events 只能列出属于“24节气、中国传统/公历节日、纪念日、三伏（初伏/中伏/末伏/入伏）、中国人力资源日”等日历事件、且在图中文案或海报里实际可见的事件名（中文艺术字或英文均可，如“小暑”“MAJOR SNOW”“九一八事变纪念日”“末伏”“QINGMING”“儿童节”）。禁止仅凭日期/常识反推；禁止把公司名、活动名、奖项名、普通文案当事件；没有就返回 []。
2) post_date_text 取页面 UI 显示的发布/发布时间原文：包括完整年月日（2026年12月25日 12:35 / 2026-12-25 12:35），也包括无年份的月日+时分或月日（如 12月25日 12:35、12月25日）——后者常见于当年微信/企业微信朋友圈详情页，请原样填入 post_date_text；也包括省略年份的短月日（如 10-1、10.1、10/1、12-17 15:11，以及微博顶部时间行“10-1 来自 vivo X300 Pro”这类带“来自 手机型号”后缀的日期行）——必须把其中的月日填进 post_date_text（填“10-1”或整行原文“10-1 来自 vivo X300 Pro”均可），绝不能因为省略年份而返回 null，也不要只写进 ui_markers；不要把海报内印刷的日期当作页面发布日期。若页面只有相对时间或相对日期显示（“几分钟前/刚刚/1小时前”、“今天 HH:MM / 昨天 HH:MM / 前天 HH:MM”、或只有时分“14:19”），post_date_text 为 null，把原文原样填到 relative_time_text（保留“今天/昨天/前天”等前缀）。微信图片查看器/图片预览页（顶部为返回箭头 + 日期时间或昵称标题（如 16:13 / 昨天 16:13 / 2026年12月22日 16:13），主体为全屏图片或海报，无「详情」页头、无「评论/发表评论」输入区；底部“赞”“评论”“详情 >”按钮可能有也可能没有）顶部的日期时间/昵称是查看器标题时间，不是详情页发布日期：post_date_text 为 null，把原文原样填入 relative_time_text。
3) 发布/相对时间的 UI 位置：微博在顶部（“微博正文”下方）；微信朋友圈、小红书、抖音、快手、QQ空间均在内容左下角。快手左下角“@用户名”下一行通常是“YYYY-MM-DD HH:MM”，务必逐字读取填入 post_date_text；抖音通常只有“刚刚/X分钟前 发布了作品”或“X分钟前”，没有日期，post_date_text 为 null。
4) platform 判定：顶部有“微博正文”→ weibo；顶部有“公开”+ 时间行“M-D 来自 <手机型号>”（如“10-1 来自 vivo X300 Pro”）+ 底部“转发/评论/赞”，或页面出现“X 阅读”/“推广” → weibo（没有“微博正文”字样、也没有「详情」页头时同样判 weibo，绝不是 qzone）；顶部有“详情”且含“来源：<手机型号>”或时间带“今天 HH:MM”字样或底部“说点什么吧” → qzone（QQ空间；“空间状态为私密”为可选、公开时可能不显示，不作为必要特征；注意 qzone 用“来源：手机型号”或「详情」页头，而“来自 <手机型号>”+“公开”的是微博）；顶部有“详情”且无手机型号来源、有“评论/发送”输入框 → wechat_moments；头像昵称+内容+左下角“X分钟前/刚刚”列表页 → wechat_moments；微信图片查看器/图片预览页（顶部为返回箭头 + 日期时间或昵称标题（16:13 / 昨天 16:13 / 2026年12月22日 16:13），主体为全屏大图/海报，无「详情」页头、无「评论/发表评论」输入区；底部“赞”“评论”“详情 >”按钮可能有也可能没有）→ wechat_moments；其中底部“详情 >”是跳转按钮，不代表当前是详情页；出现“公众号”或“服务号”字样，或左侧缩略图+右侧文章标题+下方时间的分享卡片（即使无“公众号/服务号”字样）→ wechat_official；“留下你的想法”或“公开可见”或“编辑和权限设置” → xiaohongshu；快手与抖音按以下特征严格区分（不要混淆）：快手=顶部/左上“作品列表”，或右侧“抢首评”“分享”，或底部“浏览｜看数据”“设置”，且左下角有完整“YYYY-MM-DD HH:MM” → kuaishou；抖音=右侧“赞/评论/收藏/更多(…)”，或左下角“刚刚/X分钟前 发布了作品”“1人赞过”，或右下角“公开”，且通常无页面日期 → douyin；若只看到“赞/评论/收藏/更多”而没有“抢首评/作品列表/看数据”，一律判 douyin，绝不判 kuaishou。
5) is_official_share：服务号/公众号内容、朋友圈里分享的公众号文章卡片（左侧缩略图+右侧文章标题+下方日期，即使没有“公众号/服务号”字样）、或微博/QQ空间正文里分享的“网页链接”（正文末尾蓝色可点击的“网页链接”四字，微博通常带🔗图标、QQ空间不带），返回 true；普通用户朋友圈动态/说说/微博动态（正文无“网页链接”）返回 false。
6) caption_text 必须原样保留页面正文文字（含“网页链接”四字与“🔗”图标，如有），不要改写、翻译、省略，也不要混入海报内文字。
7) link_icon_present：页面上是否出现链条/回形针等“链接图标”（如 🔗 emoji 或小图标，常见于“网页链接”旁），有则 true；看不清或不确定时返回 false。
8) ui_markers：只列出页面 UI 上的关键标记（最多 10 条，按出现顺序），不要逐条列普通正文句子：链接图标与“网页链接”文字、分享卡片（左侧缩略图+右侧标题）、页头（如“微博正文”“详情”）、底部操作按钮（如“转发/评论/赞”）、相对时间；快手/抖音页面务必列出其按钮文字（如“作品列表”“抢首评”“看数据”“设置”“分享”“评论”“更多”“公开”“发布了作品”“1人赞过”），用于区分平台。每条三个字段：kind=icon（小图标/图形）|emoji（表情符号）|symbol（符号）|text（文字）|button（按钮）；text=可见文字原文（图标给简短描述，如“链接图标”）；role=link_marker（链接标记）|share_card（分享卡片）|detail（详情页）|action（操作按钮）|other。微信页面：朋友圈/企业微信朋友圈详情页的页头「详情」→ kind=text、text=详情、role=detail；底部评论输入区（占位文字“评论”/“发表评论：”或按钮“发送”）→ kind=text 或 button、text 保留原文、role=action（分享卡片详情页底部只有“评论”占位也要列出，这是详情页必要证据）；底部右下角跳转按钮“详情 >”（文字含“>”或“›”）→ kind=button、text 保留原文“详情 >”、role=action；图片查看器/图片预览页顶部日期时间或昵称标题（2026年12月22日 16:13 / 16:13 / 昨天 16:13）也列入 → kind=text、role=other；注意查看器页不得输出「详情」role=detail；不要把底部“详情 >”按钮写成 role=detail 或 text=详情（否则会被误判为详情页）。这些只是页面元素事实，绝对不要据此判断通过/不通过。
9) 不要遗漏海报里的文字；海报可能只是页面中的**小缩略图**，也要尽量放大读取其中可见文字（含艺术字、英文、小字）；若可辨认出日历事件（如 THANKSGIVING DAY→感恩节、CHRISTMAS EVE→平安夜、CHRISTMAS DAY→圣诞节），务必填入 events（name 用中文日历事件名，evidence 保留原文）。看不清的字段返回空字符串或 null，不要编造。"""


@dataclass
class VisionExtraction:
    platform: str = "unknown"
    is_official_share: bool = False
    post_date_text: str = ""
    relative_time_text: str = ""
    caption_text: str = ""
    poster_text: str = ""
    events: list[dict[str, str]] = field(default_factory=list)
    link_icon_present: bool = False
    ui_markers: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "is_official_share": self.is_official_share,
            "post_date_text": self.post_date_text,
            "relative_time_text": self.relative_time_text,
            "caption_text": self.caption_text,
            "poster_text": self.poster_text,
            "events": self.events,
            "link_icon_present": self.link_icon_present,
            "ui_markers": self.ui_markers,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VisionExtraction":
        return cls(
            platform=str(data.get("platform") or "unknown"),
            is_official_share=bool(data.get("is_official_share")),
            post_date_text=str(data.get("post_date_text") or ""),
            relative_time_text=str(data.get("relative_time_text") or ""),
            caption_text=str(data.get("caption_text") or ""),
            poster_text=str(data.get("poster_text") or ""),
            events=[e for e in (data.get("events") or []) if isinstance(e, dict)],
            link_icon_present=bool(data.get("link_icon_present")),
            ui_markers=[m for m in (data.get("ui_markers") or []) if isinstance(m, dict)],
        )


def _clean_text(v: Any, limit: int = 4000) -> str:
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        v = " ".join(str(x) for x in v if x is not None)
    s = str(v).strip()
    return s[:limit]


def _parse_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        return v.strip().lower() in {"1", "true", "yes", "y", "是", "有"}
    return False


def _normalize_platform(v: Any) -> str:
    s = str(v or "").strip().lower()
    if not s:
        return "unknown"
    if any(k in s for k in ("朋友圈", "moments")):
        return "wechat_moments"
    if any(k in s for k in ("公众号", "official", "服务号")):
        return "wechat_official"
    if any(k in s for k in ("wechat", "微信")):
        return "wechat_detail"
    if any(k in s for k in ("weibo", "微博")):
        return "weibo"
    if any(k in s for k in ("xiaohongshu", "小红书", "xhs")):
        return "xiaohongshu"
    if any(k in s for k in ("douyin", "抖音")):
        return "douyin"
    if any(k in s for k in ("kuaishou", "快手")):
        return "kuaishou"
    if any(k in s for k in ("qzone", "qq空间", "qq 空间", "空间")):
        return "qzone"
    if s in {"unknown", "other", "none", "null", "未知", "其他"}:
        return "unknown"
    return "other"


def _iter_json_dicts(text: str):
    """从文本中逐个提取可解析的 JSON 对象（用 raw_decode 忽略对象后的多余内容）。"""
    dec = json.JSONDecoder()
    idx = 0
    while True:
        start = text.find("{", idx)
        if start < 0:
            return
        try:
            obj, consumed = dec.raw_decode(text[start:])
        except ValueError:
            idx = start + 1
            continue
        if isinstance(obj, dict):
            yield obj
        idx = start + max(1, int(consumed))


def parse_extraction(content: str) -> VisionExtraction:
    """解析模型返回的 JSON（容忍 ```json 包裹、前后解释文字、重复/多余对象）。"""
    if not content or not isinstance(content, str):
        raise DeepSeekError("empty content")
    s = content.strip()
    # 去掉 markdown 围栏标记
    s = re.sub(r"```[a-zA-Z0-9_-]*", "", s).replace("```", "")

    expected_keys = {
        "platform", "is_official_share", "post_date_text", "relative_time_text",
        "caption_text", "poster_text", "events",
    }
    candidates = list(_iter_json_dicts(s))
    if not candidates:
        raise DeepSeekError(f"no json object in content: {s[:120]}")
    data = None
    for obj in candidates:
        if expected_keys & set(obj.keys()):
            data = obj
            break
    if data is None:
        raise DeepSeekError(f"json object missing expected fields: {str(candidates[0])[:120]}")

    events: list[dict[str, str]] = []
    seen_event_keys: set[str] = set()
    raw_events = data.get("events")
    if isinstance(raw_events, list):
        for item in raw_events[:12]:
            if isinstance(item, str):
                name, evidence, source = item, item, ""
            elif isinstance(item, dict):
                name = _clean_text(item.get("name"), 80)
                evidence = _clean_text(item.get("evidence"), 160)
                source = _clean_text(item.get("source"), 20)
            else:
                continue
            if not (name or evidence):
                continue
            key = (name or evidence).strip()
            if key in seen_event_keys:
                continue
            seen_event_keys.add(key)
            events.append({"name": name, "evidence": evidence, "source": source})

    ui_markers: list[dict[str, str]] = []
    raw_markers = data.get("ui_markers")
    if isinstance(raw_markers, list):
        for item in raw_markers[:12]:
            if isinstance(item, str):
                text = _clean_text(item, 80)
                if text:
                    ui_markers.append({"kind": "text", "text": text, "role": ""})
                continue
            if not isinstance(item, dict):
                continue
            kind = _clean_text(item.get("kind"), 16).lower()
            text = _clean_text(item.get("text"), 80)
            role = _clean_text(item.get("role"), 24)
            if kind or text:
                ui_markers.append({"kind": kind or "other", "text": text, "role": role})

    return VisionExtraction(
        platform=_normalize_platform(data.get("platform")),
        is_official_share=_parse_bool(data.get("is_official_share")),
        post_date_text=_clean_text(data.get("post_date_text"), 120),
        relative_time_text=_clean_text(data.get("relative_time_text"), 80),
        caption_text=_clean_text(data.get("caption_text"), 3000),
        poster_text=_clean_text(data.get("poster_text"), 3000),
        events=events,
        link_icon_present=_parse_bool(data.get("link_icon_present")),
        ui_markers=ui_markers,
    )


def _decode(image_bytes: bytes) -> Any:
    try:
        import cv2
        import numpy as np
    except Exception as e:  # noqa: BLE001
        raise DeepSeekError(f"图像处理依赖缺失: {e}") from e
    img = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise DeepSeekError("图片无法解码")
    return img


def _jpeg_data_url(img: Any, max_side: int = 1600, *, raw_bytes: bytes | None = None) -> str:
    import cv2

    h, w = img.shape[:2]
    longest = max(h, w)
    scale = 1.0
    if longest > max_side:
        scale = max_side / float(longest)
    elif longest < 700:
        # 小图适当放大（DeepSeek 会自动放大到约 544×544，提前放大更清晰）
        scale = min(2.5, 1280.0 / float(longest))
    if abs(scale - 1.0) > 0.02:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    elif raw_bytes is not None and len(raw_bytes) > 3 and raw_bytes[:3] == b"\xff\xd8\xff":
        # 尺寸无需缩放且原图已是 JPEG：直接透传，免去一次重编码（小图/标准截图更省 CPU 与时间）
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise DeepSeekError("图片编码失败")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class DeepSeekVisionClient:
    # 方案 A（超时预算重构）：把 13s 总预算拆成「2 次有效尝试」——
    # 单次尝试上限 5.5s（5.5 + 0.3 + 5.5 ≈ 11.3s），避免旧结构「首试 10s 超时后重试仅剩 ~2.5s 必然整单超时」。
    _ATTEMPT_TIMEOUT_CAP = 5.5
    _CONNECT_TIMEOUT = 2.5
    # phase2 兜底裁剪门控：剩余预算不足 3.5s 直接跳过，避免把已成功的 phase1 结果拖成整单超时
    _PHASE2_MIN_REMAINING = 3.5

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-flash",
        timeout: float = 5.5,
        max_concurrency: int = 10,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = float(timeout)
        self._sem = asyncio.Semaphore(max(1, int(max_concurrency)))
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        """复用同一个 AsyncClient（连接池），避免每次调用重新 TLS 握手。"""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
                timeout=httpx.Timeout(self.timeout, connect=min(self._CONNECT_TIMEOUT, self.timeout)),
            )
        return self._client

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None and not client.is_closed:
            await client.aclose()

    def _build_content(self, image_bytes: bytes, *, include_fallback_crop: bool = True) -> list[dict[str, Any]]:
        img = _decode(image_bytes)
        content: list[dict[str, Any]] = [
            {"type": "text", "text": "请抽取图1（完整截图/原图）中的全部信息，严格按 JSON 输出。"},
            {
                "type": "image_url",
                "image_url": {
                    "url": _jpeg_data_url(img, 1600, raw_bytes=image_bytes),
                    "detail": "original",
                },
            },
        ]
        try:
            bbox = detect_poster_bbox(image_bytes)
        except Exception:  # noqa: BLE001
            bbox = None
        h, w = img.shape[:2]
        if bbox is not None:
            x0 = max(0, min(w - 1, int(w * bbox[0])))
            y0 = max(0, min(h - 1, int(h * bbox[1])))
            x1 = max(x0 + 1, min(w, int(w * bbox[2])))
            y1 = max(y0 + 1, min(h, int(h * bbox[3])))
            if (x1 - x0) >= 40 and (y1 - y0) >= 40:
                crop = img[y0:y1, x0:x1]
                content.extend(
                    [
                        {"type": "text", "text": "图2：图1中内嵌海报的放大裁剪（请重点识别其中文字与事件）："},
                        {"type": "image_url", "image_url": {"url": _jpeg_data_url(crop, 1280), "detail": "original"}},
                    ]
                )
        elif include_fallback_crop and h >= 300 and w >= 150:
            # 兜底（按需）：白底/小缩略图时 detect_poster_bbox 可能检不出矩形，裁中部内容区单独放大
            y0, y1 = int(h * 0.14), int(h * 0.78)
            if y1 - y0 >= 80:
                crop = img[y0:y1, 0:w]
                content.extend(
                    [
                        {"type": "text", "text": "图2：截图内容区（中部）的放大裁剪，请重点读取其中海报/图片的全部文字与事件（含缩略图里的小字、艺术字、英文）："},
                        {"type": "image_url", "image_url": {"url": _jpeg_data_url(crop, 1280), "detail": "original"}},
                    ]
                )
        return content

    async def _extract_with(
        self, content: list[dict[str, Any]], deadline: float | None
    ) -> VisionExtraction:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"
        system_msg = {"role": "system", "content": SYSTEM_PROMPT}
        retry_hint = {
            "type": "text",
            "text": "上一次输出不是单个合法 JSON 对象（有多余内容或不是 JSON）。请只输出一个 JSON 对象，不要 markdown 代码块、不要解释、不要重复输出第二个对象。",
        }

        async with self._sem:
            last_err: Exception | None = None
            for attempt in (1, 2):
                remaining = self.timeout
                if deadline is not None:
                    remaining = min(remaining, deadline - time.perf_counter() - 0.2)
                attempt_timeout = min(remaining, self._ATTEMPT_TIMEOUT_CAP)
                if attempt_timeout < 0.8:
                    raise DeepSeekError("timeout: deadline exceeded before request")
                connect_timeout = min(self._CONNECT_TIMEOUT, attempt_timeout)
                user_content = content if attempt == 1 else content + [retry_hint]
                payload: dict[str, Any] = {
                    "model": self.model,
                    "messages": [system_msg, {"role": "user", "content": user_content}],
                    "response_format": {"type": "json_object"},
                    "max_tokens": 2048,
                    # temperature=0：信息抽取任务关闭随机采样，同一张图稳定输出（否则平台/日期会时有时无）
                    "temperature": 0,
                    "top_p": 1,
                    # 关闭思考模式：只做信息抽取，降低延迟与输出 token
                    "thinking": {"type": "disabled"},
                }
                t_attempt = time.perf_counter()
                try:
                    client = self._get_client()
                    resp = await client.post(
                        url,
                        json=payload,
                        headers=headers,
                        timeout=httpx.Timeout(
                            connect=connect_timeout,
                            read=attempt_timeout,
                            write=min(3.0, attempt_timeout),
                            pool=connect_timeout,
                        ),
                    )
                    if resp.status_code == 200:
                        body = resp.json()
                        choices = body.get("choices") or []
                        if not choices:
                            raise DeepSeekError(f"no choices: {str(body)[:160]}")
                        message = choices[0].get("message") or {}
                        text = message.get("content")
                        if isinstance(text, list):
                            text = "".join(
                                str(p.get("text", "")) for p in text if isinstance(p, dict)
                            )
                        text = text or ""
                        try:
                            return parse_extraction(text)
                        except DeepSeekError as pe:
                            logger.warning(
                                "deepseek parse failed attempt=%d len=%d err=%s tail=%r",
                                attempt, len(text), pe, text[-120:],
                            )
                            last_err = pe
                            if attempt == 1:
                                continue
                            raise
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt == 1:
                        last_err = DeepSeekError(f"HTTP {resp.status_code}")
                        logger.warning(
                            "deepseek attempt=%d HTTP %d, retry in 0.4s", attempt, resp.status_code
                        )
                        await asyncio.sleep(0.4)
                        continue
                    raise DeepSeekError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                except DeepSeekError:
                    raise
                except (httpx.TimeoutException, httpx.HTTPError) as e:
                    last_err = e
                    logger.warning(
                        "deepseek attempt=%d failed: %s %s timeout=%.1fs connect=%.1fs elapsed=%dms remaining=%.1fs",
                        attempt,
                        type(e).__name__,
                        str(e)[:120],
                        attempt_timeout,
                        connect_timeout,
                        int((time.perf_counter() - t_attempt) * 1000),
                        (deadline - time.perf_counter()) if deadline is not None else -1.0,
                    )
                    if attempt == 1 and (deadline is None or deadline - time.perf_counter() > 1.2):
                        await asyncio.sleep(0.3)
                        continue
                    if isinstance(e, httpx.TimeoutException):
                        raise DeepSeekError(f"timeout: {e}") from e
                    raise DeepSeekError(f"request failed: {e}") from e
            if isinstance(last_err, httpx.TimeoutException):
                raise DeepSeekError(f"timeout: {last_err}") from last_err
            raise DeepSeekError(f"request failed: {last_err}")

    async def extract(self, image_bytes: bytes, *, deadline: float | None = None) -> VisionExtraction:
        if not self.api_key:
            raise DeepSeekError("DEEPSEEK_API_KEY 未配置")
        # 第一遍只发整图（+ 命中海报矩形时的图2），不默认发兜底裁剪，减少体积与视觉 token；
        # 图片预处理（cv2 解码/缩放/编码）放线程，避免阻塞事件循环。
        t_start = time.perf_counter()
        content = await asyncio.to_thread(self._build_content, image_bytes, include_fallback_crop=False)
        ext = await self._extract_with(content, deadline)
        phase1_ms = int((time.perf_counter() - t_start) * 1000)
        phase2_ms: int | None = None
        if not ext.events and not ext.is_official_share:
            # 抽不到事件（典型：朋友圈小缩略图）才补发中部裁剪再抽一次；
            # 门控（方案 A）：剩余预算不足则跳过，避免把已成功的 phase1 结果拖成整单超时
            remain = None if deadline is None else deadline - time.perf_counter()
            if remain is not None and remain < self._PHASE2_MIN_REMAINING:
                logger.info(
                    "deepseek skip phase2: remaining=%.1fs phase1=%dms events=%d",
                    remain, phase1_ms, len(ext.events),
                )
            else:
                t2 = time.perf_counter()
                try:
                    content2 = await asyncio.to_thread(
                        self._build_content, image_bytes, include_fallback_crop=True
                    )
                except Exception:  # noqa: BLE001
                    content2 = content
                if content2 != content:
                    try:
                        ext2 = await self._extract_with(content2, deadline)
                    except Exception as e:  # noqa: BLE001
                        logger.warning("deepseek phase2 failed: %s", type(e).__name__)
                    else:
                        phase2_ms = int((time.perf_counter() - t2) * 1000)
                        if len(ext2.events) >= len(ext.events):
                            ext = ext2
        logger.info(
            "deepseek phase1=%dms phase2=%s events=%d",
            phase1_ms, f"{phase2_ms}ms" if phase2_ms is not None else "-", len(ext.events),
        )
        return ext
