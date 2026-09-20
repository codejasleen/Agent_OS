"""URL safety checks for every outbound request the agent makes.

An LLM choosing URLs is an SSRF vector: "fetch http://169.254.169.254/..." is a
plausible-looking tool call. Both the web tools and the browser tool route
through `assert_url_allowed`, which blocks non-HTTP schemes, loopback, link-local
and private address space, and applies the configured domain allow/block lists.

The DNS resolution check matters: a public hostname can resolve to 127.0.0.1, so
checking the literal host string alone is not enough.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from urllib.parse import urlparse

from app.config.settings import Settings

ALLOWED_SCHEMES = {"http", "https"}

_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata.goog",
}


class UrlNotAllowed(Exception):
    """Raised when a URL fails a safety or policy check."""


def _is_private(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def _host_matches(host: str, patterns: list[str]) -> bool:
    """Match a hostname against a domain list, including subdomains."""
    host = host.lower().rstrip(".")
    for raw in patterns:
        pattern = raw.lower().strip().lstrip("*.").rstrip(".")
        if not pattern:
            continue
        if host == pattern or host.endswith("." + pattern):
            return True
    return False


async def assert_url_allowed(
    url: str,
    settings: Settings,
    *,
    allowed_domains: list[str] | None = None,
    blocked_domains: list[str] | None = None,
    resolve_dns: bool = True,
) -> str:
    """Validate a URL, returning it normalized. Raises `UrlNotAllowed` on refusal."""
    if not url or not url.strip():
        raise UrlNotAllowed("empty URL")

    candidate = url.strip()
    if "://" not in candidate:
        candidate = "https://" + candidate

    parsed = urlparse(candidate)
    if parsed.scheme not in ALLOWED_SCHEMES:
        raise UrlNotAllowed(
            f"scheme {parsed.scheme!r} is not permitted (only http/https)"
        )

    host = (parsed.hostname or "").lower()
    if not host:
        raise UrlNotAllowed(f"could not determine host from {url!r}")

    if host in _BLOCKED_HOSTNAMES:
        raise UrlNotAllowed(f"host {host!r} is blocked")

    blocklist = blocked_domains if blocked_domains is not None else settings.browser_blocked_domains
    if blocklist and _host_matches(host, blocklist):
        raise UrlNotAllowed(f"host {host!r} is on the configured blocklist")

    allowlist = allowed_domains if allowed_domains is not None else settings.browser_allowed_domains
    if allowlist and not _host_matches(host, allowlist):
        raise UrlNotAllowed(
            f"host {host!r} is not on the configured allowlist "
            f"({', '.join(allowlist)})"
        )

    # A literal private address, or a public name that resolves to one.
    if _is_private(host):
        raise UrlNotAllowed(f"address {host!r} is in private/reserved space")

    if resolve_dns:
        for address in await _resolve(host):
            if _is_private(address):
                raise UrlNotAllowed(
                    f"host {host!r} resolves to private address {address}; refused"
                )

    return candidate


async def _resolve(host: str) -> list[str]:
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, OSError):
        # Unresolvable hosts fail later at connection time with a clearer error.
        return []
    return [info[4][0] for info in infos]
