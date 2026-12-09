"""SSRF validation tests for vector store host/port configuration (#526)."""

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
            "169.254.0.1",
            "metadata.google.internal",
            "METADATA.GOOGLE.INTERNAL",
            "metadata.goog",
            "100.100.100.200",
            "fd00:ec2::254",
            "0.0.0.0",
            "::",
            "fe80::1",
        ],
    )
    def test_blocks_metadata_link_local_and_unspecified_hosts(self, blocked_host):
        with pytest.raises(ValueError, match="Blocked"):
            validate_host(blocked_host)

    @pytest.mark.parametrize(
        "private_ip",
        [
            "10.0.0.1",
            "172.16.0.5",
            "192.168.1.10",
            "fc00::1",
        ],
    )
    def test_blocks_private_ips_by_default_and_allows_when_opted_in(self, private_ip):
        with pytest.raises(ValueError, match="private"):
            validate_host(private_ip)

        assert validate_host(private_ip, allow_private_ips=True) == private_ip
        assert validate_host(private_ip, allowed_hosts=[private_ip]) == private_ip

    def test_allows_localhost_loopback_and_public_hostnames(self):
        assert validate_host("localhost") == "localhost"
        assert validate_host("127.0.0.1") == "127.0.0.1"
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

    @pytest.mark.parametrize("bad_port", [0, -1, 65536, 70000, True, "abc"])
    def test_rejects_invalid_ports(self, bad_port):
        with pytest.raises(ValueError):
            validate_port(bad_port)

    @pytest.mark.parametrize("good_port", [1, 8000, 65535, "8000"])
    def test_accepts_valid_ports(self, good_port):
        assert validate_port(good_port) == int(good_port)

    def test_env_allowlist_permits_private_ip(self, monkeypatch):
        monkeypatch.setenv("LLAMAFARM_ALLOWED_VECTOR_STORE_HOSTS", "10.0.0.42")
        assert validate_host("10.0.0.42") == "10.0.0.42"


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
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch("chromadb.HttpClient", return_value=mock_client) as mock_http,
        ):
            ChromaStore.clear_client_cache("http://localhost:18000")
            store = ChromaStore(
                config={
                    "collection_name": "test",
                    "host": "localhost",
                    "port": 18000,
                },
                project_dir=temp_dir,
            )
            assert store.host == "localhost"
            assert store.port == 18000
            mock_http.assert_called_once_with(host="localhost", port=18000)
            ChromaStore.clear_client_cache("http://localhost:18000")

    def test_validate_vector_store_endpoint_none_passthrough(self):
        assert validate_vector_store_endpoint(None, None) == (None, None)

    def test_chroma_store_empty_env_port_uses_persistent_client(self, monkeypatch):
        monkeypatch.setenv("CHROMADB_PORT", "")
        monkeypatch.delenv("CHROMADB_HOST", raising=False)
        mock_persistent = MagicMock()
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch(
                "chromadb.PersistentClient", return_value=mock_persistent
            ) as mock_pclient,
        ):
            store = ChromaStore(
                config={"collection_name": "test"},
                project_dir=temp_dir,
            )
            assert store.port is None
            mock_pclient.assert_called_once()
            ChromaStore.clear_client_cache(f"persistent://{store.persist_directory}")
