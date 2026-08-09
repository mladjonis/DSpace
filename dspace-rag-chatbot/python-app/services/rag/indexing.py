from __future__ import annotations
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union
from api.schemas import IndexReport
from services.container import ServiceContainer
from services.rag.base import RagComponent
from services.rag.responses import index_report

logger = logging.getLogger(__name__)


class DocumentIndexer(RagComponent):
    def __init__(self, container: ServiceContainer) -> None:
        super().__init__(container)

    def _document_to_chunks(
        self, doc: Dict[str, Any]
    ) -> Optional[List[Dict[str, Any]]]:
        doc_id = self.solr_service.get_document_id(doc)
        if not doc_id:
            logger.warning("Document without ID found, skipping")
            return None

        if self.extraction_strategy == "field_list":
            extracted = self.solr_service.extract_by_field_list(
                doc, self.extraction_field_list
            )
            content = extracted["combined_content"]
            is_structured = True
        else:
            content = self.solr_service.extract_combined_content(doc)
            is_structured = False

        if not content or len(content.strip()) < 10:
            logger.warning("Document %s has no meaningful content, skipping", doc_id)
            return None

        metadata = self.solr_service.get_document_metadata(doc)

        if is_structured:
            chunks = self.chunking_service.create_chunks_with_preserved_structure(
                content, doc_id, metadata
            )
        else:
            chunks = self.chunking_service.create_chunks(content, doc_id, metadata)

        return chunks

    def _embed_and_store_chunks(
        self, chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        if not chunks:
            return {"success": True, "stored": 0}

        chunk_contents = [chunk["content"] for chunk in chunks]
        chunk_ids = [chunk["chunk_id"] for chunk in chunks]
        chunk_metadatas = [chunk["metadata"] for chunk in chunks]

        embeddings = self.embedding_service.create_embeddings_batch(chunk_contents)

        successful_content: List[str] = []
        successful_embeddings: List[Any] = []
        successful_chunk_ids: List[str] = []
        successful_metadatas: List[Dict[str, Any]] = []

        for i, embedding in enumerate(embeddings):
            if embedding is not None:
                successful_content.append(chunk_contents[i])
                successful_embeddings.append(embedding)
                successful_chunk_ids.append(chunk_ids[i])
                successful_metadatas.append(chunk_metadatas[i])

        if not successful_embeddings:
            logger.warning("No embeddings were created successfully for this batch")
            return {"success": False, "stored": 0}

        success = self.vector_db_service.add_documents(
            content_data=successful_content,
            embeddings=successful_embeddings,
            solr_ids=successful_chunk_ids,
            metadatas=successful_metadatas,
        )
        return {
            "success": bool(success),
            "stored": len(successful_embeddings) if success else 0,
        }

    def index_all_documents(
        self,
        max_docs: Optional[int] = None,
        batch_size: int = 100,
        clear_first: bool = False,
    ) -> IndexReport:
        start_time = datetime.now(timezone.utc)
        logger.info("Starting document indexing...")

        if batch_size is None or batch_size <= 0:
            return index_report(
                success=False,
                message="batch_size must be a positive integer",
            )

        if clear_first:
            logger.info("Clearing existing vector database...")
            if not self.vector_db_service.clear_collection():
                return index_report(
                    success=False,
                    message="Failed to clear vector database",
                )

        documents = self.solr_service.get_all_documents(max_docs=max_docs)
        total_docs = len(documents)
        logger.info("Retrieved %d documents from Solr", total_docs)

        if not documents:
            return index_report(
                success=False,
                message="No documents found in Solr",
                total_chunks=0,
            )

        doc_count = 0
        failed_count = 0
        failed_doc_ids: List[str] = []
        total_chunks = 0
        add_failed = False

        for batch_start in range(0, total_docs, batch_size):
            batch_end = min(batch_start + batch_size, total_docs)
            batch_docs = documents[batch_start:batch_end]

            logger.info(
                "Processing batch %d (documents %d-%d of %d)...",
                batch_start // batch_size + 1,
                batch_start + 1,
                batch_end,
                total_docs,
            )

            batch_chunks: List[Dict[str, Any]] = []
            batch_doc_count = 0
            for doc in batch_docs:
                chunks = self._document_to_chunks(doc)
                if chunks is None:
                    failed_count += 1
                    doc_id = self.solr_service.get_document_id(doc)
                    if doc_id:
                        failed_doc_ids.append(doc_id)
                    continue
                batch_chunks.extend(chunks)
                batch_doc_count += 1
                doc_count += 1

            if not batch_chunks:
                logger.info("No chunks created for this batch")
                continue

            report = self._embed_and_store_chunks(batch_chunks)
            total_chunks += report["stored"]
            if not report["success"]:
                add_failed = True

            logger.info(
                "Processed batch %d: %d documents, %d chunks",
                batch_start // batch_size + 1,
                batch_doc_count,
                len(batch_chunks),
            )

        total_in_db = self.vector_db_service.get_count()
        if total_chunks == 0:
            return index_report(
                success=False,
                message="No embeddings were created successfully",
                failed=total_docs,
                total_chunks=0,
                total_in_db=total_in_db,
            )

        if hasattr(self.cache_service, "set_last_indexed_at"):
            self.cache_service.set_last_indexed_at(
                start_time.strftime("%Y-%m-%dT%H:%M:%SZ")
            )

        return index_report(
            success=not add_failed,
            message=f"Indexed {doc_count} documents ({total_chunks} chunks)",
            indexed=doc_count,
            total_chunks=total_chunks,
            failed=failed_count,
            failed_ids=failed_doc_ids,
            total_in_db=total_in_db,
            last_indexed_at=start_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

    def index_by_resource_ids(
        self, resource_ids: Union[str, List[str]]
    ) -> IndexReport:
        if isinstance(resource_ids, str):
            resource_ids = [resource_ids]

        if not resource_ids:
            return index_report(
                success=False,
                message="No resource IDs provided",
            )

        logger.info("Starting indexing for %d resource ID(s)...", len(resource_ids))

        all_chunks: List[Dict[str, Any]] = []
        doc_count = 0
        failed_ids: List[str] = []

        for resource_id in resource_ids:
            doc = self.solr_service.get_document_by_id(resource_id)
            if not doc:
                logger.warning(
                    "Document with resource ID %s not found in Solr", resource_id
                )
                failed_ids.append(resource_id)
                continue

            doc_id = self.solr_service.get_document_id(doc)
            if doc_id:
                self.vector_db_service.delete_by_parent_id(doc_id)

            chunks = self._document_to_chunks(doc)
            if chunks is None:
                failed_ids.append(resource_id)
                continue
            all_chunks.extend(chunks)
            doc_count += 1

        if not all_chunks:
            return index_report(
                success=False,
                message="No valid documents found for the provided resource IDs",
                failed=len(resource_ids),
                failed_ids=failed_ids,
            )

        logger.info(
            "Processing %d documents (%d chunks)...", doc_count, len(all_chunks)
        )

        report = self._embed_and_store_chunks(all_chunks)
        logger.info("Created %d embeddings successfully", report["stored"])

        if report["stored"] == 0:
            return index_report(
                success=False,
                message="No embeddings were created successfully",
                failed=len(resource_ids),
                failed_ids=failed_ids,
            )

        return index_report(
            success=report["success"],
            message=(
                f"Indexed {doc_count} out of {len(resource_ids)} documents "
                f"({report['stored']} chunks)"
            ),
            indexed=doc_count,
            total_chunks=report["stored"],
            failed=len(failed_ids),
            failed_ids=failed_ids,
            total_in_db=self.vector_db_service.get_count(),
        )

    def index_delta(
        self,
        since: Optional[str] = None,
        batch_size: int = 100,
    ) -> IndexReport:
        start_time = datetime.now(timezone.utc)

        if not since and hasattr(self.cache_service, "get_last_indexed_at"):
            since = self.cache_service.get_last_indexed_at()

        if not since:
            return index_report(
                success=False,
                message=(
                    "Provide `since` explicitly or run a full index first so `last_indexed_at` can be seeded (redis must be up)"
                ),
            )

        logger.info("index_delta starting with cursor since=%s", since)
        documents = self.solr_service.get_documents_modified_since(
            since=since, batch_size=batch_size or 100
        )

        if not documents:
            if hasattr(self.cache_service, "set_last_indexed_at"):
                self.cache_service.set_last_indexed_at(
                    start_time.strftime("%Y-%m-%dT%H:%M:%SZ")
                )
            return index_report(
                success=True,
                message=f"No documents modified since {since}",
                last_indexed_at=start_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            )

        logger.info("Delta: %d document(s) to re-index", len(documents))

        all_chunks: List[Dict[str, Any]] = []
        doc_count = 0
        failed_ids: List[str] = []

        for doc in documents:
            doc_id = self.solr_service.get_document_id(doc)
            if not doc_id:
                logger.warning("Delta: document without ID encountered, skipping")
                continue

            self.vector_db_service.delete_by_parent_id(doc_id)

            chunks = self._document_to_chunks(doc)
            if chunks is None:
                failed_ids.append(doc_id)
                continue
            all_chunks.extend(chunks)
            doc_count += 1

        if not all_chunks:
            return index_report(
                success=False,
                message="Delta candidates found but none produced indexable chunks",
                failed=len(failed_ids),
                failed_ids=failed_ids,
            )

        report = self._embed_and_store_chunks(all_chunks)

        if hasattr(self.cache_service, "set_last_indexed_at"):
            self.cache_service.set_last_indexed_at(
                start_time.strftime("%Y-%m-%dT%H:%M:%SZ")
            )

        return index_report(
            success=report["success"],
            message=f"Delta-indexed {doc_count} document(s) ({report['stored']} chunks)",
            indexed=doc_count,
            total_chunks=report["stored"],
            failed=len(failed_ids),
            failed_ids=failed_ids,
            total_in_db=self.vector_db_service.get_count(),
            last_indexed_at=start_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
