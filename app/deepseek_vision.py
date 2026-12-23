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
  "post_date_text": "页面显示的发布日期原文，如 2026年07月07日 22:31 / 12月17日 15:11 / 26-11-26 14:53 / 2026-12-20 18:55；没有则 null",
  "relative_time_text": "页面仅显示相对时间时的原文，如 1分钟前 / 刚刚 / 2分钟前；没有则 null",
  "caption_text": "页面正文/文案原文（不含海报内文字）",
  "poster_text": "海报/图片内所有可辨认文字（含艺术字、英文、竖排、小字）",
  "events": [{"name": "事件名称", "evidence": "图中可见的事件原文", "source": "caption|poster"}],
  "link_icon_present": true/false,
  "ui_markers": [{"kind": "icon|emoji|symbol|text|button", "text": "可见文字或图标简述", "role": "link_marker|share_card|detail|action|other"}]
}
规则：
1) events 只能列出属于“24节气、中国传统/公历节日、纪念日、三伏（初伏/中伏/末伏/入伏）、中国人力资源日”等日历事件、且在图中文案或海报里实际可见的事件名（中文艺术字或英文均可，如“小暑”“MAJOR SNOW”“九一八事变纪念日”“末伏”“QINGMING”“儿童节”）。禁止仅凭日期/常识反推；禁止把公司名、活动名、奖项名、普通文案当事件；没有就返回 []。
2) post_date_text 只取页面 UI 显示的发布/发布时间，不要把海报内印刷的日期当作页面发布日期；若页面只有“几分钟前/刚刚/昨天/1小时前”等相对时间，post_date_text 为 null，把原文填到 relative_time_text。
3) 发布/相对时间的 UI 位置：微博在顶部（“微博正文”下方）；微信朋友圈、小红书、抖音、快手、QQ空间均在内容左下角。请只在该位置读取发布/相对时间。
4) platform 判定：顶部有“微博正文”→ weibo；顶部有“详情”且含“来源：<手机型号>”或时间带“今天 HH:MM”字样或底部“说点什么吧” → qzone（QQ空间；“空间状态为私密”为可选、公开时可能不显示，不作为必要特征）；顶部有“详情”且无手机型号来源、有“评论/发送”输入框 → wechat_moments；头像昵称+内容+左下角“X分钟前/刚刚”列表页 → wechat_moments；出现“公众号”或“服务号”字样，或左侧缩略图+右侧文章标题+下方时间的分享卡片（即使无“公众号/服务号”字样）→ wechat_official；左下角日期+“赞/抢首评/收藏/分享” → kuaishou；“留下你的想法”或“公开可见”或“编辑和权限设置” → xiaohongshu；“赞/评论/收藏/更多”+左下角相对时间 → douyin。
5) is_official_share：服务号/公众号内容、朋友圈里分享的公众号文章卡片（左侧缩略图+右侧文章标题+下方日期，即使没有“公众号/服务号”字样）、或微博/QQ空间正文里分享的“网页链接”（正文末尾蓝色可点击的“网页链接”四字，微博通常带🔗图标、QQ空间不带），返回 true；普通用户朋友圈动态/说说/微博动态（正文无“网页链接”）返回 false。
6) caption_text 必须原样保留页面正文文字（含“网页链接”四字与“🔗”图标，如有），不要改写、翻译、省略，也不要混入海报内文字。
7) link_icon_present：页面上是否出现链条/回形针等“链接图标”（如 🔗 emoji 或小图标，常见于“网页链接”旁），有则 true；看不清或不确定时返回 false。
8) ui_markers：只列出页面 UI 上的关键标记（最多 8 条，按出现顺序），不要逐条列普通正文句子：链接图标与“网页链接”文字、分享卡片（左侧缩略图+右侧标题）、页头（如“微博正文”“详情”）、底部操作按钮（如“转发/评论/赞”）、相对时间。每条三个字段：kind=icon（小图标/图形）|emoji（表情符号）|symbol（符号）|text（文字）|button（按钮）；text=可见文字原文（图标给简短描述，如“链接图标”）；role=link_marker（链接标记）|share_card（分享卡片）|detail（详情页）|action（操作按钮）|other。这些只是页面元素事实，绝对不要据此判断通过/不通过。
9) 不要遗漏海报里的文字；看不清的字段返回空字符串或 null，不要编造。"""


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


def _jpeg_data_url(img: Any, max_side: int = 1600) -> str:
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
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise DeepSeekError("图片编码失败")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class DeepSeekVisionClient:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-flash",
        timeout: float = 10.0,
        max_concurrency: int = 6,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = float(timeout)
        self._sem = asyncio.Semaphore(max(1, int(max_concurrency)))

    def _build_content(self, image_bytes: bytes) -> list[dict[str, Any]]:
        img = _decode(image_bytes)
        content: list[dict[str, Any]] = [
            {"type": "text", "text": "请抽取图1（完整截图/原图）中的全部信息，严格按 JSON 输出。"},
            {"type": "image_url", "image_url": {"url": _jpeg_data_url(img, 1600), "detail": "original"}},
        ]
        try:
            bbox = detect_poster_bbox(image_bytes)
        except Exception:  # noqa: BLE001
            bbox = None
        if bbox is not None:
            h, w = img.shape[:2]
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
        return content

    async def extract(self, image_bytes: bytes, *, deadline: float | None = None) -> VisionExtraction:
        if not self.api_key:
            raise DeepSeekError("DEEPSEEK_API_KEY 未配置")
        content = self._build_content(image_bytes)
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
                if remaining < 0.8:
                    raise DeepSeekError("deadline exceeded before request")
                user_content = content if attempt == 1 else content + [retry_hint]
                payload: dict[str, Any] = {
                    "model": self.model,
                    "messages": [system_msg, {"role": "user", "content": user_content}],
                    "response_format": {"type": "json_object"},
                    "max_tokens": 2048,
                    # 关闭思考模式：只做信息抽取，降低延迟与输出 token
                    "thinking": {"type": "disabled"},
                }
                try:
                    async with httpx.AsyncClient(
                        timeout=httpx.Timeout(remaining, connect=min(4.0, remaining))
                    ) as client:
                        resp = await client.post(url, json=payload, headers=headers)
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
                        await asyncio.sleep(0.4)
                        continue
                    raise DeepSeekError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                except DeepSeekError:
                    raise
                except (httpx.TimeoutException, httpx.HTTPError) as e:
                    last_err = e
                    if attempt == 1 and (deadline is None or deadline - time.perf_counter() > 1.2):
                        await asyncio.sleep(0.3)
                        continue
                    raise DeepSeekError(f"request failed: {e}") from e
            raise DeepSeekError(f"request failed: {last_err}")
