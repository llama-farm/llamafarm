"""ChromaDB vector store implementation."""

import json
import os
import threading
from pathlib import Path
from typing import Any

import chromadb

from core.base import Document, VectorStore
from core.logging import RAGStructLogger
from core.validation import validate_vector_store_endpoint
from utils.hash_utils import DeduplicationTracker

logger = RAGStructLogger("rag.components.stores.chroma_store.chroma_store")


class ChromaStore(VectorStore):
    """ChromaDB vector store implementation."""

    # Class-level client cache to prevent multiple clients for the same database
    _client_cache: dict[str, chromadb.ClientAPI] = {}
    _client_cache_lock = threading.Lock()
    _collection_setup_lock = threading.Lock()

    def __init__(
        self,
        name: str = "ChromaStore",
        config: dict[str, Any] | None = None,
        project_dir: Path | None = None,
    ):
        super().__init__(name, config, project_dir)  # type: ignore
        config = config or {}
        self.collection_name = config.get("collection_name", "documents")
        # Support environment variable override for Docker deployment
        # This allows docker-compose to set CHROMADB_HOST and CHROMADB_PORT
        # to connect to the chromadb-server service
        raw_host = config.get("host")
        if isinstance(raw_host, str):
            raw_host = raw_host.strip() or None
        env_host = (os.getenv("CHROMADB_HOST") or "").strip() or None
        self.host = raw_host if raw_host is not None else env_host

        raw_port = config.get("port")
        if isinstance(raw_port, str):
            raw_port = raw_port.strip() or None
        env_port = (os.getenv("CHROMADB_PORT") or "").strip() or None
        effective_port = raw_port if raw_port is not None else env_port

        allow_private_ips = config.get("allow_private_ips", False)
        if not isinstance(allow_private_ips, bool):
            raise ValueError(
                f"Invalid allow_private_ips value {allow_private_ips!r}: must be a boolean."
            )

        self.host, self.port = validate_vector_store_endpoint(
            self.host,
            effective_port,
            allow_private_ips=allow_private_ips,
        )
        self.embedding_dimension = max(
            config.get("embedding_dimension", 768), 1
        )  # Ensure positive

        # Get distance metric from config, default to cosine for best compatibility
        self.distance_metric = config.get("distance_metric", "cosine")

        # Validate distance metric
        valid_metrics = ["cosine", "l2", "ip"]
        if self.distance_metric not in valid_metrics:
            logger.warning(
                f"Invalid distance metric '{self.distance_metric}', using 'cosine'"
            )
            self.distance_metric = "cosine"

        # Initialize ChromaDB client (with caching for persistent clients)
        if self.host and self.port:
            # HTTP client - connects to ChromaDB server (recommended for production)
            # This prevents multi-process write conflicts (issue #279)
            client_key = f"http://{self.host}:{self.port}"
            logger.info(
                f"Using ChromaDB HTTP client connecting to {self.host}:{self.port}"
            )
            self.client = self._get_or_create_client(
                client_key, lambda: chromadb.HttpClient(host=self.host, port=self.port)
            )
        else:
            # Persistent client - for local development only
            # WARNING: Multiple processes writing to the same persistent client can cause conflicts
            # Use client cache to ensure only one client per database path
            client_key = f"persistent://{self.persist_directory}"
            logger.info(
                f"Using ChromaDB persistent client with persist_directory: {self.persist_directory}"
            )
            logger.warning(
                "Persistent client mode: ensure only one process writes to ChromaDB at a time. "
                "For production, use client-server mode with host/port configuration."
            )
            self.client = self._get_or_create_client(
                client_key,
                lambda: chromadb.PersistentClient(path=self.persist_directory),
            )

        self._setup_collection()

        # Initialize deduplication tracker
        self.deduplication_enabled = config.get("enable_deduplication", True)
        self.dedup_tracker = (
            DeduplicationTracker() if self.deduplication_enabled else None
        )

    @classmethod
    def _get_or_create_client(
        cls, client_key: str, client_factory
    ) -> chromadb.ClientAPI:
        """Get or create a ChromaDB client from the cache.

        This ensures that multiple ChromaStore instances using the same database
        path share the same underlying client, preventing database contention.

        Args:
            client_key: Unique key identifying the client (e.g., path or host:port)
            client_factory: Callable that creates a new client if one doesn't exist

        Returns:
            ChromaDB client instance
        """
        with cls._client_cache_lock:
            if client_key not in cls._client_cache:
                logger.info(f"Creating new ChromaDB client for: {client_key}")
                cls._client_cache[client_key] = client_factory()
            else:
                logger.debug(f"Reusing existing ChromaDB client for: {client_key}")
            return cls._client_cache[client_key]

    @classmethod
    def clear_client_cache(cls, client_key: str | None = None) -> None:
        """Clear the client cache.

        Args:
            client_key: Specific client key to remove. If None, clears entire cache.
        """
        with cls._client_cache_lock:
            if client_key:
                if client_key in cls._client_cache:
                    logger.info(f"Removing client from cache: {client_key}")
                    del cls._client_cache[client_key]
            else:
                logger.info("Clearing entire ChromaDB client cache")
                cls._client_cache.clear()

    def validate_config(self) -> bool:
        """Validate configuration."""
        try:
            # Test connection
            self.client.heartbeat()
            return True
        except Exception as e:
            logger.error(f"Failed to connect to ChromaDB: {e}")
            return False

    def _setup_collection(self):
        """Setup or get collection."""
        # Use lock to prevent race conditions across multiple ChromaStore instances
        with ChromaStore._collection_setup_lock:
            # Map our metric names to ChromaDB's HNSW space names
            metric_map = {
                "cosine": "cosine",
                "l2": "l2",
                "ip": "ip",  # inner product
            }

            # Use get_or_create_collection for atomic collection access
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": metric_map.get(self.distance_metric, "cosine")},
            )
            logger.info(
                f"Collection ready: {self.collection_name} with {self.distance_metric} distance"
            )

    def _parse_metadata(self, metadata: dict[str, Any]) -> dict[str, Any]:
        """Parse JSON strings in metadata back to Python objects.

        ChromaDB stores nested objects as JSON strings, so we need to parse them
        back when retrieving documents.

        Args:
            metadata: Raw metadata from ChromaDB

        Returns:
            Parsed metadata with nested objects restored
        """
        parsed = {}
        for key, value in metadata.items():
            if isinstance(value, str):
                # Try to parse as JSON if it looks like JSON
                if value.startswith("{") or value.startswith("["):
                    try:
                        parsed[key] = json.loads(value)
                    except (json.JSONDecodeError, ValueError):
                        # Not valid JSON, keep as string
                        parsed[key] = value
                else:
                    parsed[key] = value
            else:
                parsed[key] = value
        return parsed

    def add_documents(self, documents: list[Document]) -> bool:
        """Add documents to the vector store with deduplication support."""
        try:
            if not documents:
                return True

            # Prepare data for ChromaDB
            ids: list[str] = []
            embeddings = []
            metadatas = []
            documents_content = []
            skipped_duplicates = 0

            for doc in documents:
                if not doc.embeddings:
                    logger.warning(f"Document {doc.id} has no embeddings, skipping")
                    continue

                # Check for duplicates if deduplication is enabled
                if self.deduplication_enabled and self.dedup_tracker and doc.metadata:
                    document_hash = doc.metadata.get("document_hash")
                    chunk_hash = doc.metadata.get("chunk_hash")
                    source_hash = doc.metadata.get("source_hash")

                    # Check if this document or chunk already exists
                    is_duplicate_doc = (
                        document_hash
                        and self.dedup_tracker.is_duplicate_document(document_hash)
                    )
                    is_duplicate_chunk = (
                        chunk_hash and self.dedup_tracker.is_duplicate_chunk(chunk_hash)
                    )
                    is_duplicate_source = (
                        source_hash
                        and self.dedup_tracker.is_duplicate_source(source_hash)
                    )

                    if is_duplicate_doc or is_duplicate_chunk or is_duplicate_source:
                        logger.debug(f"Skipping duplicate document {doc.id}")
                        skipped_duplicates += 1
                        continue

                    # Check if document already exists in ChromaDB by ID
                    if self._document_exists(doc.id):
                        logger.debug(
                            f"Document {doc.id} already exists in collection, skipping"
                        )
                        skipped_duplicates += 1
                        continue

                    # Register in dedup tracker
                    if document_hash:
                        self.dedup_tracker.register_document(
                            document_hash, doc.id, source_hash or ""
                        )
                    if chunk_hash:
                        self.dedup_tracker.register_chunk(chunk_hash, doc.id)

                ids.append(doc.id or f"doc_{len(ids)}")
                embeddings.append(doc.embeddings)

                # Clean metadata - ChromaDB only accepts str, int, float, bool, None
                cleaned_metadata = {}

                # Always include the source if available
                if doc.source:
                    cleaned_metadata["source"] = doc.source

                if doc.metadata:
                    for key, value in doc.metadata.items():
                        if value is None:
                            # Skip None values as ChromaDB doesn't accept them
                            continue
                        elif isinstance(value, (str, int, float, bool)):
                            cleaned_metadata[key] = value
                        elif isinstance(value, list):
                            # Convert lists to comma-separated strings (no spaces after commas for test compatibility)
                            # Filter out None values from lists
                            filtered_list = [str(v) for v in value if v is not None]
                            if (
                                filtered_list
                            ):  # Only add if list is not empty after filtering
                                cleaned_metadata[key] = ",".join(filtered_list)
                        elif isinstance(value, dict):
                            # Convert dicts to JSON string, filtering out None values
                            import json

                            filtered_dict = {
                                k: v for k, v in value.items() if v is not None
                            }
                            if (
                                filtered_dict
                            ):  # Only add if dict is not empty after filtering
                                cleaned_metadata[key] = json.dumps(filtered_dict)
                        else:
                            # Convert other types to string
                            str_value = str(value)
                            if (
                                str_value != "None"
                            ):  # Don't add string representations of None
                                cleaned_metadata[key] = str_value

                metadatas.append(cleaned_metadata)
                documents_content.append(doc.content)

            if not ids:
                logger.warning(
                    "No valid documents with embeddings to add (all may be duplicates)"
                )
                return []  # Return empty list when no documents were added

            # DEBUG: Check for duplicate IDs
            id_counts = {}
            for id in ids:
                id_counts[id] = id_counts.get(id, 0) + 1
            duplicates = {id: count for id, count in id_counts.items() if count > 1}
            if duplicates:
                print(f"DUPLICATE IDS FOUND: {duplicates}")
                # Remove duplicates, keeping only first occurrence
                seen_ids = set()
                unique_data = []
                for i, id in enumerate(ids):
                    if id not in seen_ids:
                        seen_ids.add(id)
                        unique_data.append(
                            (ids[i], embeddings[i], metadatas[i], documents_content[i])
                        )

                ids = [d[0] for d in unique_data]
                embeddings = [d[1] for d in unique_data]
                metadatas = [d[2] for d in unique_data]
                documents_content = [d[3] for d in unique_data]
                print(f"Removed duplicates, now have {len(ids)} unique documents")

            # Add to ChromaDB
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=documents_content,
            )

            if skipped_duplicates > 0:
                logger.info(
                    f"Added {len(ids)} documents, skipped {skipped_duplicates} duplicates"
                )
            else:
                logger.info(f"Added {len(ids)} documents to ChromaDB collection")
            return ids  # Return the list of IDs that were actually added

        except Exception as e:
            logger.error(f"Failed to add documents to ChromaDB: {e}")
            print(f"ERROR STORING DOCUMENTS: {e}")  # DEBUG
            import traceback

            traceback.print_exc()  # DEBUG
            return False

    def search(
        self,
        query: str = None,
        top_k: int = 10,
        query_embedding: list[float] | None = None,
        where: dict[str, Any] | None = None,
        **kwargs,
    ) -> list[Document]:
        """Search for similar documents."""
        try:
            if query_embedding is None:
                # If no embedding provided, we can't search
                # In a real implementation, you'd embed the query here
                logger.warning("No query embedding provided for search")
                return []

            query_params = {"query_embeddings": [query_embedding], "n_results": top_k}

            # Add metadata filtering if provided
            if where:
                query_params["where"] = where

            results = self.collection.query(**query_params)

            documents = []
            if results and results["ids"] and results["ids"][0]:
                for i, doc_id in enumerate(results["ids"][0]):
                    content = (
                        results["documents"][0][i]
                        if results["documents"] and results["documents"][0]
                        else ""
                    )
                    metadata = (
                        results["metadatas"][0][i]
                        if results["metadatas"] and results["metadatas"][0]
                        else {}
                    )

                    # Parse JSON strings in metadata (ChromaDB stores nested objects as JSON)
                    metadata = self._parse_metadata(metadata)

                    # Add distance/score to metadata
                    # Convert distance to similarity score (ChromaDB returns distances, lower is better)
                    if results["distances"] and results["distances"][0]:
                        distance = results["distances"][0][i]
                        metadata["_score"] = (
                            distance  # Keep original distance for reference
                        )

                        # Convert distance to similarity score based on metric type
                        if self.distance_metric == "cosine":
                            # Cosine distance: 0 = identical, 2 = opposite
                            # Convert to similarity: 1 - (distance / 2)
                            if distance == 0:
                                similarity = 1.0
                            elif distance >= 2:
                                similarity = 0.0
                            else:
                                similarity = 1.0 - (distance / 2.0)

                        elif self.distance_metric == "l2":
                            # L2 (Euclidean) distance: 0 = identical, larger = more different
                            # For unnormalized embeddings, distances can be very large
                            # Use inverse transformation with scaling
                            if distance == 0:
                                similarity = 1.0
                            else:
                                # Adjust scale based on typical embedding norms
                                # This maps distances to similarities in range (0, 1]
                                similarity = 1.0 / (1.0 + distance / 100.0)

                        elif self.distance_metric == "ip":
                            # Inner product: higher = more similar (opposite of distance)
                            # For normalized embeddings, ranges from -1 to 1
                            # ChromaDB may return negative of IP as distance
                            similarity = max(0.0, min(1.0, (1.0 + distance) / 2.0))

                        else:
                            # Fallback for unknown metrics
                            similarity = 1.0 / (1.0 + distance)

                        metadata["similarity_score"] = similarity

                    # Preserve source from metadata if available
                    # Try multiple fields that might contain the source
                    source = (
                        metadata.get("file_path")
                        or metadata.get("source")
                        or metadata.get("file_name")
                        or "unknown"
                    )

                    doc = Document(
                        id=doc_id, content=content, metadata=metadata, source=source
                    )
                    documents.append(doc)

            return documents

        except Exception as e:
            logger.error(f"Failed to search ChromaDB: {e}")
            return []

    def delete_collection(self) -> bool:
        """Delete the collection."""
        try:
            self.client.delete_collection(name=self.collection_name)
            logger.info(f"Deleted collection: {self.collection_name}")
            # Recreate collection for continued use
            self._setup_collection()
            return True
        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")
            return False

    def get_document(self, doc_id: str) -> Document | None:
        """Get a specific document by ID."""
        try:
            results = self.collection.get(ids=[doc_id])
            if results and results["ids"] and results["ids"][0] == doc_id:
                content = results["documents"][0] if results["documents"] else ""
                metadata = results["metadatas"][0] if results["metadatas"] else {}

                # Parse JSON strings in metadata
                metadata = self._parse_metadata(metadata)

                return Document(id=doc_id, content=content, metadata=metadata)
            return None
        except Exception as e:
            logger.error(f"Failed to get document {doc_id}: {e}")
            return None

    def get_documents_by_metadata(
        self, metadata_filter: dict[str, Any]
    ) -> list[Document]:
        """Get documents matching a metadata filter.

        Args:
            metadata_filter: Key-value pairs to match against document metadata.

        Returns:
            List of matching documents.
        """
        try:
            results = self.collection.get(
                where=metadata_filter, include=["documents", "metadatas"]
            )

            documents = []
            if results and results["ids"]:
                for i, doc_id in enumerate(results["ids"]):
                    content = results["documents"][i] if results["documents"] else ""
                    metadata = results["metadatas"][i] if results["metadatas"] else {}
                    metadata = self._parse_metadata(metadata)
                    documents.append(
                        Document(id=doc_id, content=content, metadata=metadata)
                    )

            return documents

        except Exception as e:
            logger.error(f"Failed to get documents by metadata: {e}")
            return []

    def delete_documents(self, doc_ids: list[str]) -> int:
        """Delete documents by their IDs.

        Args:
            doc_ids: List of document IDs to delete.

        Returns:
            Number of documents deleted.
        """
        try:
            if not doc_ids:
                return 0

            self.collection.delete(ids=doc_ids)
            logger.info(f"Deleted {len(doc_ids)} documents from ChromaDB")
            return len(doc_ids)
        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            raise

    def _document_exists(self, doc_id: str) -> bool:
        """Check if a document with the given ID already exists."""
        try:
            results = self.collection.get(ids=[doc_id], include=[])
            return bool(results and results["ids"] and doc_id in results["ids"])
        except Exception:
            return False

    def get_collection_info(self) -> dict[str, Any]:
        """Get information about the collection."""
        try:
            count = self.collection.count()
            return {
                "name": self.collection_name,
                "count": count,  # Keep as "count" for test compatibility
                "document_count": count,  # Also provide "document_count" for other uses
                "persist_directory": self.persist_directory,
            }
        except Exception as e:
            logger.error(f"Failed to get collection info: {e}")
            return {"error": str(e)}

    def list_documents(
        self,
        limit: int = 100,
        offset: int = 0,
        include_content: bool = False,
    ) -> tuple[list[Document], int]:
        """List documents in the collection with pagination.

        Note: ChromaDB stores chunks, not documents. This method returns all chunks
        and lets the caller aggregate them into documents if needed.

        Args:
            limit: Maximum number of chunks to return
            offset: Number of chunks to skip
            include_content: Whether to include document content in results

        Returns:
            Tuple of (list of Document objects, total count in collection)
        """
        try:
            total_count = self.collection.count()

            if total_count == 0:
                return [], 0

            # Build include list
            include = ["metadatas"]
            if include_content:
                include.append("documents")

            # Get documents with pagination
            results = self.collection.get(
                limit=limit,
                offset=offset,
                include=include,
            )

            documents = []
            if results and results["ids"]:
                for i, doc_id in enumerate(results["ids"]):
                    metadata = (
                        results["metadatas"][i] if results.get("metadatas") else {}
                    )
                    content = ""
                    if include_content and results.get("documents"):
                        content = results["documents"][i] or ""

                    # Parse JSON strings in metadata
                    metadata = self._parse_metadata(metadata)

                    # Get source from metadata
                    source = (
                        metadata.get("file_path")
                        or metadata.get("source")
                        or metadata.get("file_name")
                    )

                    doc = Document(
                        id=doc_id,
                        content=content,
                        metadata=metadata,
                        source=source,
                    )
                    documents.append(doc)

            return documents, total_count

        except Exception as e:
            logger.error(f"Failed to list documents from ChromaDB: {e}")
            return [], 0

    @classmethod
    def get_description(cls) -> str:
        """Get store description."""
        return "ChromaDB vector store for persistent document storage and similarity search."
