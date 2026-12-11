"""Endpoint validation utilities to prevent SSRF in vector store configs."""

import ipaddress
import os
import re
import socket

BLOCKED_METADATA_HOSTNAMES = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
    }
)

BLOCKED_METADATA_IPS = frozenset(
    {
        ipaddress.ip_address("169.254.169.254"),
        ipaddress.ip_address("100.100.100.200"),
        ipaddress.ip_address("fd00:ec2::254"),
    }
)

_UNSAFE_HOST_CHARS_RE = re.compile(r"[\s/@?#\\]")
_DIGITS_RE = re.compile(r"^\d+$")


def _normalize_host_token(value: str) -> str:
    return value.strip().strip("[]").rstrip(".").lower()


def _parse_allowed_hosts(allowed_hosts: set[str] | list[str] | None) -> set[str]:
    hosts: set[str] = set()
    if allowed_hosts:
        hosts.update(_normalize_host_token(h) for h in allowed_hosts if h and h.strip())
    env_hosts = os.getenv("LLAMAFARM_ALLOWED_VECTOR_STORE_HOSTS", "")
    if env_hosts:
        hosts.update(
            _normalize_host_token(h) for h in env_hosts.split(",") if h.strip()
        )
    return hosts


def _is_private_ips_env_enabled() -> bool:
    return os.getenv(
        "LLAMAFARM_ALLOW_PRIVATE_VECTOR_STORE_IPS", ""
    ).strip().lower() in {"1", "true", "yes"}


def validate_port(port: int | str) -> int:
    """Validate that a TCP port is an integer in 1..65535."""
    if isinstance(port, bool) or not isinstance(port, (int, str)):
        raise ValueError(f"Invalid port: {port!r}. Must be an integer in 1..65535.")
    if isinstance(port, str):
        stripped = port.strip()
        if not _DIGITS_RE.match(stripped):
            raise ValueError(f"Invalid port: {port!r}. Must be an integer in 1..65535.")
        port_int = int(stripped)
    else:
        port_int = port

    if not (1 <= port_int <= 65535):
        raise ValueError(f"Port {port_int} out of valid range (1..65535).")
    return port_int


def _validate_ip_address(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
    raw_host: str,
    *,
    allow_private_ips: bool,
    is_explicitly_allowed: bool,
) -> None:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    if (
        ip in BLOCKED_METADATA_IPS
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_unspecified
    ):
        raise ValueError(
            f"Blocked vector store IP {raw_host!r}: metadata, link-local, multicast, "
            "and unspecified addresses are not allowed."
        )

    # Loopback (127.0.0.1 / ::1) is allowed for local development; RFC1918/ULA
    # private ranges require explicit opt-in via allow_private_ips or allowed_hosts.
    if (
        ip.is_private
        and not ip.is_loopback
        and not allow_private_ips
        and not is_explicitly_allowed
    ):
        raise ValueError(
            f"Blocked private vector store IP {raw_host!r}. "
            "Set LLAMAFARM_ALLOW_PRIVATE_VECTOR_STORE_IPS=true or "
            "LLAMAFARM_ALLOWED_VECTOR_STORE_HOSTS to allow private network addresses."
        )


def validate_host(
    host: str,
    *,
    allow_private_ips: bool | None = None,
    allowed_hosts: set[str] | list[str] | None = None,
) -> str:
    """Validate a vector store hostname or IP against SSRF targets.

    Returns the validated literal IP or the first validated DNS-resolved IP
    (preventing DNS rebinding between validation and client connection).
    """
    if not isinstance(host, str) or not host.strip():
        raise ValueError("Vector store host must be a non-empty string.")

    cleaned = host.strip()
    if "://" in cleaned or _UNSAFE_HOST_CHARS_RE.search(cleaned):
        raise ValueError(
            f"Invalid vector store host {host!r}: must be a bare hostname or IP "
            "without scheme, path, or credentials."
        )

    normalized = _normalize_host_token(cleaned)
    if not normalized:
        raise ValueError("Vector store host must be a non-empty string.")

    if normalized in BLOCKED_METADATA_HOSTNAMES:
        raise ValueError(
            f"Blocked vector store host {host!r}: cloud metadata endpoints are not allowed."
        )

    effective_allow_private = (
        _is_private_ips_env_enabled()
        if allow_private_ips is None
        else allow_private_ips
    )
    explicitly_allowed = _parse_allowed_hosts(allowed_hosts)
    is_explicitly_allowed = normalized in explicitly_allowed

    try:
        ip = ipaddress.ip_address(normalized)
    except ValueError:
        # Hostname: resolve DNS if available, validate every resolved address,
        # and pin the connection target to a validated resolved IP.
        try:
            addr_infos = socket.getaddrinfo(normalized, None)
        except OSError:
            addr_infos = []

        pinned_ipv4: ipaddress.IPv4Address | None = None
        pinned_ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
        for info in addr_infos:
            resolved_raw = info[4][0]
            resolved_norm = _normalize_host_token(resolved_raw.split("%", 1)[0])
            try:
                resolved_ip = ipaddress.ip_address(resolved_norm)
            except ValueError:
                continue
            _validate_ip_address(
                resolved_ip,
                host,
                allow_private_ips=effective_allow_private,
                is_explicitly_allowed=is_explicitly_allowed,
            )
            if pinned_ip is None:
                pinned_ip = resolved_ip
            if isinstance(resolved_ip, ipaddress.IPv4Address) and pinned_ipv4 is None:
                pinned_ipv4 = resolved_ip

        if pinned_ipv4 is not None:
            return str(pinned_ipv4)
        if pinned_ip is not None:
            return f"[{pinned_ip}]"
        return cleaned

    _validate_ip_address(
        ip,
        host,
        allow_private_ips=effective_allow_private,
        is_explicitly_allowed=is_explicitly_allowed,
    )
    if isinstance(ip, ipaddress.IPv6Address):
        return f"[{ip}]"
    return str(ip)


def validate_vector_store_endpoint(
    host: str | None,
    port: int | str | None,
    *,
    allow_private_ips: bool | None = None,
    allowed_hosts: set[str] | list[str] | None = None,
) -> tuple[str | None, int | None]:
    """Validate optional vector store host and port configuration."""
    validated_host = (
        validate_host(
            host,
            allow_private_ips=allow_private_ips,
            allowed_hosts=allowed_hosts,
        )
        if host is not None
        else None
    )
    validated_port = validate_port(port) if port is not None else None
    return validated_host, validated_port
