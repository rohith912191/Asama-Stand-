"""Outbound webhook security: SSRF + DNS-rebinding defence.

A hostname that looked public at registration can later resolve to 169.254.169.254 or 10.x (DNS rebinding),
so we RE-RESOLVE at delivery time, require EVERY returned address to be globally routable, and then
CONNECT TO THE VALIDATED IP (pinning) while keeping the original hostname for TLS SNI/certificate
verification and the Host header. No redirects are followed; responses are size-capped.

DEV ONLY: hosts listed in ASAMA_WEBHOOK_ALLOWED_HOSTS may resolve to private addresses (docker-compose
service names); ASAMA_ALLOW_HTTP_WEBHOOKS permits plain http. Production leaves both empty.
"""
from __future__ import annotations
import http.client, ipaddress, socket, ssl
from urllib.parse import urlparse
from . import config


class Blocked(Exception):
    pass


def is_public_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str.split("%")[0])
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def _parse(url: str):
    u = urlparse(url)
    if u.scheme not in ("https", "http") or not u.hostname:
        raise Blocked("webhook_url must be an http(s) URL")
    if u.scheme == "http" and not config.ALLOW_HTTP_WEBHOOKS:
        raise Blocked("webhook_url must use https")
    if u.username or u.password:
        raise Blocked("credentials in webhook_url are not allowed")
    port = u.port or (443 if u.scheme == "https" else 80)
    if port in config.BLOCKED_PORTS:
        raise Blocked(f"port {port} is not allowed")
    return u, u.hostname.lower(), port


def resolve_checked(host: str, port: int) -> list[str]:
    """Resolve NOW and return only validated addresses. Raises Blocked if anything is non-public."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise Blocked(f"cannot resolve {host}: {e}")
    ips = []
    for info in infos:
        ip = info[4][0]
        if ip not in ips:
            ips.append(ip)
    if not ips:
        raise Blocked(f"{host} has no addresses")
    if host not in config.WEBHOOK_ALLOWED_HOSTS:
        bad = [ip for ip in ips if not is_public_ip(ip)]
        if bad:                                   # ONE private record poisons the whole answer
            raise Blocked(f"{host} resolves to non-public address {bad[0]}")
    return sorted(ips, key=lambda i: ":" in i)    # IPv4 first


def validate_webhook_url(url: str) -> None:
    """Registration-time check (fail closed). Delivery re-checks, because DNS can change."""
    u, host, port = _parse(url)
    resolve_checked(host, port)


class _PinnedHTTP(http.client.HTTPConnection):
    def __init__(self, host, port, ip, timeout):
        super().__init__(host, port, timeout=timeout)
        self._ip = ip

    def connect(self):
        self.sock = socket.create_connection((self._ip, self.port), self.timeout)


class _PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, host, port, ip, timeout):
        super().__init__(host, port, timeout=timeout, context=ssl.create_default_context())
        self._ip = ip

    def connect(self):
        sock = socket.create_connection((self._ip, self.port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)   # verifies cert for the HOSTNAME


def post(url: str, body: bytes, headers: dict, timeout: float | None = None) -> tuple[int, bytes]:
    """POST with re-resolution + IP pinning. Returns (status, body<=64KB). Raises Blocked / OSError."""
    timeout = timeout or config.WEBHOOK_TIMEOUT
    u, host, port = _parse(url)
    last: Exception | None = None
    for ip in resolve_checked(host, port):
        conn = (_PinnedHTTPS if u.scheme == "https" else _PinnedHTTP)(host, port, ip, timeout)
        try:
            path = (u.path or "/") + (f"?{u.query}" if u.query else "")
            conn.request("POST", path, body=body, headers={**headers, "Host": u.netloc,
                                                          "Content-Length": str(len(body))})
            resp = conn.getresponse()
            data = resp.read(config.WEBHOOK_MAX_RESPONSE_BYTES + 1)[: config.WEBHOOK_MAX_RESPONSE_BYTES]
            if 300 <= resp.status < 400:
                raise Blocked("redirects are not followed")
            return resp.status, data
        except (OSError, http.client.HTTPException) as e:
            last = e
        finally:
            conn.close()
    raise last or Blocked("no reachable address")
