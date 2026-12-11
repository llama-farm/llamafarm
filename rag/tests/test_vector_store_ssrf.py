"""SSRF validation tests for vector store host/port configuration (#526)."""

import socket
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from components.stores.chroma_store.chroma_store import ChromaStore
from core.validation import validate_host, validate_port, validate_vector_store_endpoint


class TestVectorStoreEndpointValidation:
    """Unit tests for core.validation SSRF helpers."""

    @pytest.mark.parametrize(
        "blocked_host",
        [
            "169.254.169.254",
            "169.254.169.254.",
            "169.254.0.1",
            "metadata.google.internal",
            "metadata.google.internal.",
            "METADATA.GOOGLE.INTERNAL",
            "metadata.goog",
            "100.100.100.200",
            "fd00:ec2::254",
            "fd00:ec2:0::254",
            "0.0.0.0",
            "::",
            "fe80::1",
            "[::ffff:100.100.100.200]",
            "::ffff:169.254.169.254",
        ],
    )
    def test_blocks_metadata_link_local_and_unspecified_hosts(self, blocked_host):
        with pytest.raises(ValueError, match="Blocked"):
            validate_host(blocked_host)
        with pytest.raises(ValueError, match="Blocked"):
            validate_host(blocked_host, allow_private_ips=True)
        with pytest.raises(ValueError, match="Blocked"):
            validate_host(blocked_host, allowed_hosts=[blocked_host])

    @pytest.mark.parametrize(
        ("private_ip", "expected"),
        [
            ("10.0.0.1", "10.0.0.1"),
            ("172.16.0.5", "172.16.0.5"),
            ("192.168.1.10", "192.168.1.10"),
            ("fc00::1", "[fc00::1]"),
            ("::ffff:10.0.0.1", "::ffff:10.0.0.1"),
        ],
    )
    def test_blocks_private_ips_by_default_and_allows_when_opted_in(
        self, private_ip, expected
    ):
        with pytest.raises(ValueError, match="private"):
            validate_host(private_ip)

        expected_out = (
            "[::ffff:10.0.0.1]" if private_ip == "::ffff:10.0.0.1" else expected
        )
        assert validate_host(private_ip, allow_private_ips=True) == expected_out
        assert validate_host(private_ip, allowed_hosts=[private_ip]) == expected_out

    def test_allows_localhost_loopback_and_public_hostnames(self):
        assert validate_host("localhost") in {"127.0.0.1", "[::1]"}
        assert validate_host("127.0.0.1") == "127.0.0.1"
        with patch("core.validation.socket.getaddrinfo", side_effect=OSError):
            assert validate_host("chromadb.example.com") == "chromadb.example.com"

    @pytest.mark.parametrize(
        "malformed_host",
        [
            "",
            "   ",
            "http://169.254.169.254",
            "user@127.0.0.1",
            "localhost/admin",
            "localhost?foo=bar",
        ],
    )
    def test_rejects_malformed_or_url_hosts(self, malformed_host):
        with pytest.raises(ValueError):
            validate_host(malformed_host)

    @pytest.mark.parametrize("bad_port", [0, -1, 65536, 70000, True, "abc", 8000.5])
    def test_rejects_invalid_ports(self, bad_port):
        with pytest.raises(ValueError):
            validate_port(bad_port)

    @pytest.mark.parametrize("good_port", [1, 8000, 65535, "8000"])
    def test_accepts_valid_ports(self, good_port):
        assert validate_port(good_port) == int(good_port)

    def test_env_allowlist_permits_private_ip(self, monkeypatch):
        monkeypatch.setenv(
            "LLAMAFARM_ALLOWED_VECTOR_STORE_HOSTS", "[fd00::5],10.0.0.42"
        )
        assert validate_host("10.0.0.42") == "10.0.0.42"
        assert validate_host("fd00::5") == "[fd00::5]"

    def test_dns_resolved_metadata_or_private_ip_is_blocked(self):
        fake_meta = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 0))
        ]
        with (
            patch("core.validation.socket.getaddrinfo", return_value=fake_meta),
            pytest.raises(ValueError, match="Blocked"),
        ):
            validate_host("evil-rebind.example.com")

        fake_priv = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 0))]
        with patch("core.validation.socket.getaddrinfo", return_value=fake_priv):
            with pytest.raises(ValueError, match="private"):
                validate_host("internal-alias.example.com")
            assert (
                validate_host("internal-alias.example.com", allow_private_ips=True)
                == "10.0.0.5"
            )

    def test_env_allow_private_ips_permits_private_ip(self, monkeypatch):
        monkeypatch.setenv("LLAMAFARM_ALLOW_PRIVATE_VECTOR_STORE_IPS", "true")
        assert validate_host("10.0.0.42") == "10.0.0.42"
        fake_priv = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 0))]
        with patch("core.validation.socket.getaddrinfo", return_value=fake_priv):
            assert validate_host("internal-alias.example.com") == "10.0.0.5"


class TestChromaStoreSSRFProtection:
    """Verify ChromaStore rejects SSRF host/port before creating an HttpClient."""

    def test_chroma_store_rejects_metadata_ip_before_http_client(self):
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch("chromadb.HttpClient") as mock_http_client,
        ):
            with pytest.raises(ValueError, match="Blocked"):
                ChromaStore(
                    config={
                        "collection_name": "test",
                        "host": "169.254.169.254",
                        "port": 80,
                    },
                    project_dir=temp_dir,
                )
            mock_http_client.assert_not_called()

    def test_chroma_store_rejects_invalid_port_before_http_client(self):
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch("chromadb.HttpClient") as mock_http_client,
        ):
            with pytest.raises(ValueError, match="range"):
                ChromaStore(
                    config={
                        "collection_name": "test",
                        "host": "localhost",
                        "port": 99999,
                    },
                    project_dir=temp_dir,
                )
            mock_http_client.assert_not_called()

    def test_chroma_store_allows_valid_localhost_http_client(self):
        mock_client = MagicMock()
        fake_localhost = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))]
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch("core.validation.socket.getaddrinfo", return_value=fake_localhost),
            patch("chromadb.HttpClient", return_value=mock_client) as mock_http,
        ):
            ChromaStore.clear_client_cache("http://127.0.0.1:18000")
            store = ChromaStore(
                config={
                    "collection_name": "test",
                    "host": "localhost",
                    "port": 18000,
                },
                project_dir=temp_dir,
            )
            assert store.host == "127.0.0.1"
            assert store.port == 18000
            mock_http.assert_called_once_with(host="127.0.0.1", port=18000)
            ChromaStore.clear_client_cache("http://127.0.0.1:18000")

    def test_validate_vector_store_endpoint_none_passthrough(self):
        assert validate_vector_store_endpoint(None, None) == (None, None)

    def test_chroma_store_empty_env_port_uses_persistent_client(self, monkeypatch):
        monkeypatch.setenv("CHROMADB_PORT", "")
        monkeypatch.setenv("CHROMADB_HOST", "")
        mock_persistent = MagicMock()
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch(
                "chromadb.PersistentClient", return_value=mock_persistent
            ) as mock_pclient,
        ):
            store = ChromaStore(
                config={"collection_name": "test", "host": "", "port": ""},
                project_dir=temp_dir,
            )
            assert store.host is None
            assert store.port is None
            mock_pclient.assert_called_once()
            ChromaStore.clear_client_cache(f"persistent://{store.persist_directory}")

    def test_chroma_store_ignores_config_allow_private_ips(self):
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch("chromadb.HttpClient") as mock_http_client,
        ):
            with pytest.raises(ValueError, match="private"):
                ChromaStore(
                    config={
                        "collection_name": "test",
                        "host": "10.0.0.5",
                        "port": 8000,
                        "allow_private_ips": True,
                    },
                    project_dir=temp_dir,
                )
            mock_http_client.assert_not_called()

    def test_chroma_store_allows_private_ip_via_worker_env(self, monkeypatch):
        monkeypatch.setenv("LLAMAFARM_ALLOW_PRIVATE_VECTOR_STORE_IPS", "true")
        mock_client = MagicMock()
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch("chromadb.HttpClient", return_value=mock_client) as mock_http,
        ):
            ChromaStore.clear_client_cache("http://10.0.0.5:8000")
            store = ChromaStore(
                config={
                    "collection_name": "test",
                    "host": "10.0.0.5",
                    "port": 8000,
                },
                project_dir=temp_dir,
            )
            assert store.host == "10.0.0.5"
            assert store.port == 8000
            mock_http.assert_called_once_with(host="10.0.0.5", port=8000)
            ChromaStore.clear_client_cache("http://10.0.0.5:8000")
