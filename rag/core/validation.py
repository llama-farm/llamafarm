"""Endpoint validation utilities to prevent SSRF in vector store configs."""

import ipaddress
import os
import re

BLOCKED_METADATA_HOSTS = frozenset(
    {
        "169.254.169.254",
        "metadata.google.internal",
        "metadata.goog",
        "100.100.100.200",
        "fd00:ec2::254",
    }
)

_UNSAFE_HOST_CHARS_RE = re.compile(r"[\s/@?#\\]")


def _parse_allowed_hosts(allowed_hosts: set[str] | list[str] | None) -> set[str]:
    hosts: set[str] = set()
    if allowed_hosts:
        hosts.update(h.strip().lower() for h in allowed_hosts if h and h.strip())
    env_hosts = os.getenv("LLAMAFARM_ALLOWED_VECTOR_STORE_HOSTS", "")
    if env_hosts:
        hosts.update(h.strip().lower() for h in env_hosts.split(",") if h.strip())
    return hosts


def validate_port(port: int | str) -> int:
    """Validate that a TCP port is an integer in 1..65535."""
    if isinstance(port, bool):
        raise ValueError(f"Invalid port: {port!r}. Must be an integer in 1..65535.")
    try:
        port_int = int(port)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid port: {port!r}. Must be an integer in 1..65535."
        ) from exc
    if not (1 <= port_int <= 65535):
        raise ValueError(f"Port {port_int} out of valid range (1..65535).")
    return port_int


def validate_host(
    host: str,
    *,
    allow_private_ips: bool = False,
    allowed_hosts: set[str] | list[str] | None = None,
) -> str:
    """Validate a vector store hostname or IP against SSRF targets."""
    if not isinstance(host, str) or not host.strip():
        raise ValueError("Vector store host must be a non-empty string.")

    cleaned = host.strip()
    if "://" in cleaned or _UNSAFE_HOST_CHARS_RE.search(cleaned):
        raise ValueError(
            f"Invalid vector store host {host!r}: must be a bare hostname or IP without scheme, path, or credentials."
        )

    normalized = cleaned.strip("[]").lower()
    if normalized in BLOCKED_METADATA_HOSTS:
        raise ValueError(
            f"Blocked vector store host {host!r}: cloud metadata endpoints are not allowed."
        )

    explicitly_allowed = _parse_allowed_hosts(allowed_hosts)
    if normalized in explicitly_allowed:
        return cleaned

    try:
        ip = ipaddress.ip_address(normalized)
    except ValueError:
        # Hostname (not an IP literal)
        return cleaned

    if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
        raise ValueError(
            f"Blocked vector store IP {host!r}: link-local, multicast, and unspecified addresses are not allowed."
        )

    # Loopback (127.0.0.1 / ::1) is allowed for local development; RFC1918/ULA
    # private ranges require explicit opt-in via allow_private_ips or allowed_hosts.
    if ip.is_private and not ip.is_loopback and not allow_private_ips:
        raise ValueError(
            f"Blocked private vector store IP {host!r}. "
            "Set allow_private_ips=True or LLAMAFARM_ALLOWED_VECTOR_STORE_HOSTS to allow private network addresses."
        )

    return cleaned


def validate_vector_store_endpoint(
    host: str | None,
    port: int | str | None,
    *,
    allow_private_ips: bool = False,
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
