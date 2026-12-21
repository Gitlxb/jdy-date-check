"""图片下载：超时、体积上限、重定向上限、SSRF 防护（默认拒绝内网地址）。"""
from __future__ import annotations

import asyncio
import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import httpx


class DownloadError(Exception):
    pass


def _ip_is_public(addr: str) -> bool:
    ip = ipaddress.ip_address(addr)
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


async def _validate_url(url: str, allow_private: bool) -> None:
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise DownloadError("invalid url")
    if allow_private:
        return
    port = p.port or (443 if p.scheme == "https" else 80)
    try:
        infos = await asyncio.to_thread(socket.getaddrinfo, p.hostname, port, 0, socket.SOCK_STREAM)
    except OSError as e:
        raise DownloadError(f"dns failed: {e}") from e
    for info in infos:
        addr = info[4][0]
        if not _ip_is_public(addr):
            raise DownloadError("blocked private address")


async def download_image(
    url: str,
    *,
    timeout: float = 2.5,
    max_bytes: int = 15 * 1024 * 1024,
    allow_private: bool = False,
) -> bytes:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    current = url
    headers = {"User-Agent": "jdy-date-check/1.0"}
    async with httpx.AsyncClient(follow_redirects=False, headers=headers) as client:
        for _ in range(4):
            await _validate_url(current, allow_private)
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise DownloadError("timeout")
            try:
                async with client.stream(
                    "GET",
                    current,
                    timeout=httpx.Timeout(remaining, connect=min(1.5, remaining)),
                ) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("location")
                        if not loc:
                            raise DownloadError("redirect without location")
                        current = urljoin(current, loc)
                        continue
                    if resp.status_code != 200:
                        raise DownloadError(f"http {resp.status_code}")
                    total = 0
                    chunks: list[bytes] = []
                    async for chunk in resp.aiter_bytes(65536):
                        total += len(chunk)
                        if total > max_bytes:
                            raise DownloadError("image too large")
                        chunks.append(chunk)
                    if total == 0:
                        raise DownloadError("empty body")
                    return b"".join(chunks)
            except httpx.TimeoutException as e:
                raise DownloadError("timeout") from e
            except httpx.HTTPError as e:
                raise DownloadError(f"http error: {e}") from e
    raise DownloadError("too many redirects")
