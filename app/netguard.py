"""SSRF protection for user-supplied provider URLs."""
import ipaddress
import socket
from urllib.parse import urlsplit


def resolve_host(host: str) -> list[str]:                 # separate function so tests can stub DNS
    return sorted({i[4][0] for i in socket.getaddrinfo(host, None)})


def check_url(url: str, allow_private: bool = False) -> str:
    """Return the normalised URL or raise ValueError with a user-safe reason."""
    u = urlsplit((url or "").strip())
    if u.scheme not in ("https", "http") or not u.hostname:
        raise ValueError("The base URL must start with https:// and include a host")
    if u.username or u.password:
        raise ValueError("Do not put credentials in the URL")
    if u.scheme == "http" and not allow_private:
        raise ValueError("The base URL must use https://")
    try:
        addrs = [str(ipaddress.ip_address(u.hostname))]
    except ValueError:
        try:
            addrs = resolve_host(u.hostname)
        except OSError:
            raise ValueError("The host name could not be resolved") from None
    if not allow_private:
        for a in addrs:
            ip = ipaddress.ip_address(a)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
                raise ValueError("That address is not allowed (private, loopback or internal networks are blocked)")
    return url.strip().rstrip("/")
