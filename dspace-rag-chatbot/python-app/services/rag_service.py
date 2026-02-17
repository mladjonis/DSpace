from typing import List, Dict, Any, Optional, Union
from services.solr_service import SolrService
from services.vector_db_service import VectorDBService
from services.openai_service import OpenAIService
from services.chunking_service import ChunkingService
from services.query_analysis_service import QueryAnalysisService
from services.cache_service import CacheService
from config import Config


class RAGService:
    def __init__(self):
        self.solr_service = SolrService()
        self.vector_db_service = VectorDBService()
        self.openai_service = OpenAIService()
        self.chunking_service = ChunkingService()
        self.max_retrieved_docs = Config.MAX_RETRIEVED_DOCS
        
        self.cache_service = CacheService()
        
        self.enable_metadata_filtering = Config.ENABLE_METADATA_FILTERING
        if self.enable_metadata_filtering:
            self.query_analysis_service = QueryAnalysisService(cache_service=self.cache_service)
            print("Metadata filtering enabled - queries will be analyzed for filter criteria")
        else:
            self.query_analysis_service = None
            print("Metadata filtering disabled")
        
        self.use_sentence_transformers = Config.USE_SENTENCE_TRANSFORMERS
        if self.use_sentence_transformers:
            print(f'use_sentence_transformers: {self.use_sentence_transformers}')
            try:
                from services.sentence_transformer_service import SentenceTransformerService
                self.embedding_service = SentenceTransformerService()
                print(f"Using Sentence Transformers for embeddings: {Config.SENTENCE_TRANSFORMER_MODEL}")
            except ImportError as e:
                print(f"Warning: Sentence Transformers not available ({e}). Falling back to OpenAI.")
                self.use_sentence_transformers = False
                self.embedding_service = self.openai_service
                print(f"Using OpenAI for embeddings: {Config.OPENAI_EMBEDDING_MODEL}")
        else:
            self.embedding_service = self.openai_service
            print(f"Using OpenAI for embeddings: {Config.OPENAI_EMBEDDING_MODEL}")
        
        self.enable_hybrid_search = Config.ENABLE_HYBRID_SEARCH
        if self.enable_hybrid_search:
            print(f"Hybrid search enabled (BM25 + Vector with RRF, k={Config.RRF_K})")
        else:
            print("Hybrid search disabled (vector-only)")
        
        self.extraction_strategy = Config.CONTENT_EXTRACTION_STRATEGY
        self.extraction_field_list = Config.EXTRACTION_FIELD_LIST
        print(f"Using content extraction strategy: {self.extraction_strategy}")
    
    def index_all_documents(
        self,
        max_docs: Optional[int] = None,
        batch_size: int = 100,
        clear_first: bool = False
    ) -> Dict[str, Any]:
        print("Starting document indexing...")
        
        if batch_size is None:
            batch_size = 100
        if batch_size <= 0:
            return {
                'success': False,
                'message': 'batch_size must be a positive integer',
                'indexed': 0,
                'failed': 0
            }
        
        if clear_first:
            print("Clearing existing vector database...")
            success = self.vector_db_service.clear_collection()
            if not success:
                return {
                    'success': False,
                    'message': 'Failed to clear vector database',
                    'indexed': 0,
                    'failed': 0
                }
        
        documents = self.solr_service.get_all_documents(max_docs=max_docs)
        total_docs = len(documents)
        print(f"Retrieved {total_docs} documents from Solr")
        
        if not documents:
            return {
                'success': False,
                'message': 'No documents found in Solr',
                'indexed': 0,
                'failed': 0,
                'total_chunks': 0
            }
        
        doc_count = 0
        failed_count = 0
        failed_doc_ids = []
        total_chunks = 0
        add_failed = False
        
        for batch_start in range(0, total_docs, batch_size):
            batch_end = min(batch_start + batch_size, total_docs)
            batch_docs = documents[batch_start:batch_end]

            print(f"\n Processing batch {batch_start // batch_size + 1} (documents {batch_start + 1}-{batch_end} of {total_docs})...")
            
            batch_chunks = []
            batch_doc_count = 0
            
            for doc in batch_docs:
                doc_id = self.solr_service.get_document_id(doc)
                if not doc_id:
                    print("Warning: Document without ID found, skipping")
                    failed_count += 1
                    continue
                
                if self.extraction_strategy == 'field_list':
                    extracted = self.solr_service.extract_by_field_list(
                        doc, self.extraction_field_list
                    )
                    content = extracted['combined_content']
                    is_structured = True
                else:
                    content = self.solr_service.extract_combined_content(doc)
                    is_structured = False
                
                if not content or len(content.strip()) < 10:
                    print(f"Warning: Document {doc_id} has no meaningful content, skipping")
                    failed_count += 1
                    failed_doc_ids.append(doc_id)
                    continue
                
                metadata = self.solr_service.get_document_metadata(doc)
                
                if is_structured:
                    chunks = self.chunking_service.create_chunks_with_preserved_structure(
                        content, doc_id, metadata
                    )
                else:
                    chunks = self.chunking_service.create_chunks(
                        content, doc_id, metadata
                    )
                
                batch_chunks.extend(chunks)
                batch_doc_count += 1
                doc_count += 1
            
            if not batch_chunks:
                print("No chunks created for this batch")
                continue
            
            chunk_contents = [chunk['content'] for chunk in batch_chunks]
            chunk_ids = [chunk['chunk_id'] for chunk in batch_chunks]
            chunk_metadatas = [chunk['metadata'] for chunk in batch_chunks]
            
            embeddings = self.embedding_service.create_embeddings_batch(chunk_contents)
            
            successful_content = []
            successful_embeddings = []
            successful_chunk_ids = []
            successful_metadatas = []
            
            for i, embedding in enumerate(embeddings):
                if embedding is not None:
                    successful_content.append(chunk_contents[i])
                    successful_embeddings.append(embedding)
                    successful_chunk_ids.append(chunk_ids[i])
                    successful_metadatas.append(chunk_metadatas[i])
            
            if successful_embeddings:
                success = self.vector_db_service.add_documents(
                    content_data=successful_content,
                    embeddings=successful_embeddings,
                    solr_ids=successful_chunk_ids,
                    metadatas=successful_metadatas
                )
                if success:
                    total_chunks += len(successful_embeddings)
                else:
                    add_failed = True
            else:
                print("No embeddings were created successfully for this batch")
            
            print(
                f"Processed batch {batch_start // batch_size + 1}: "
                f"{batch_doc_count} documents, {len(batch_chunks)} chunks"
            )
        
        total_in_db = self.vector_db_service.get_count()
        if total_chunks == 0:
            return {
                'success': False,
                'message': 'No embeddings were created successfully',
                'indexed': 0,
                'failed': total_docs,
                'total_chunks': 0,
                'total_in_db': total_in_db
            }
        
        return {
            'success': not add_failed,
            'message': f'Indexed {doc_count} documents ({total_chunks} chunks)',
            'indexed': doc_count,
            'total_chunks': total_chunks,
            'failed': failed_count,
            'failed_ids': failed_doc_ids,
            'total_in_db': total_in_db
        }
    
    def index_by_resource_ids(self, resource_ids: Union[str, List[str]]) -> Dict[str, Any]:
        if isinstance(resource_ids, str):
            resource_ids = [resource_ids]
        
        if not resource_ids:
            return {
                'success': False,
                'message': 'No resource IDs provided',
                'indexed': 0,
                'failed': 0
            }
        
        print(f"Starting indexing for {len(resource_ids)} resource ID(s)...")
        
        all_chunks = []
        doc_count = 0
        failed_ids = []
        
        for resource_id in resource_ids:
            doc = self.solr_service.get_document_by_id(resource_id)
            
            if not doc:
                print(f"Warning: Document with resource ID {resource_id} not found in Solr")
                failed_ids.append(resource_id)
                continue
            
            doc_id = self.solr_service.get_document_id(doc)
            if not doc_id:
                print(f"Warning: Document {resource_id} has no valid ID, skipping")
                failed_ids.append(resource_id)
                continue
            
            if self.extraction_strategy == 'field_list':
                extracted = self.solr_service.extract_by_field_list(doc, self.extraction_field_list)
                content = extracted['combined_content']
                is_structured = True
            else:
                content = self.solr_service.extract_combined_content(doc)
                is_structured = False
            
            if not content or len(content.strip()) < 10:
                print(f"Warning: Document {resource_id} has no meaningful content, skipping")
                failed_ids.append(resource_id)
                continue
            
            metadata = self.solr_service.get_document_metadata(doc)
            
            if is_structured:
                chunks = self.chunking_service.create_chunks_with_preserved_structure(
                    content, doc_id, metadata
                )
            else:
                chunks = self.chunking_service.create_chunks(
                    content, doc_id, metadata
                )
            
            all_chunks.extend(chunks)
            doc_count += 1
        
        if not all_chunks:
            return {
                'success': False,
                'message': f'No valid documents found for the provided resource IDs',
                'indexed': 0,
                'failed': len(resource_ids),
                'failed_ids': failed_ids
            }
        
        print(f"Processing {doc_count} documents ({len(all_chunks)} chunks)...")
        
        chunk_contents = [chunk['content'] for chunk in all_chunks]
        chunk_ids = [chunk['chunk_id'] for chunk in all_chunks]
        chunk_metadatas = [chunk['metadata'] for chunk in all_chunks]
        
        embeddings = self.embedding_service.create_embeddings_batch(chunk_contents)
        
        successful_content = []
        successful_embeddings = []
        successful_chunk_ids = []
        successful_metadatas = []
        
        for i, embedding in enumerate(embeddings):
            if embedding is not None:
                successful_content.append(chunk_contents[i])
                successful_embeddings.append(embedding)
                successful_chunk_ids.append(chunk_ids[i])
                successful_metadatas.append(chunk_metadatas[i])
        
        print(f"Created {len(successful_embeddings)} embeddings successfully")
        
        if successful_embeddings:
            success = self.vector_db_service.add_documents(
                content_data=successful_content,
                embeddings=successful_embeddings,
                solr_ids=successful_chunk_ids,
                metadatas=successful_metadatas
            )
            
            return {
                'success': success,
                'message': f'Indexed {doc_count} out of {len(resource_ids)} documents ({len(successful_embeddings)} chunks)',
                'indexed': doc_count,
                'total_chunks': len(successful_embeddings),
                'failed': len(failed_ids),
                'failed_ids': failed_ids,
                'total_in_db': self.vector_db_service.get_count()
            }
        else:
            return {
                'success': False,
                'message': 'No embeddings were created successfully',
                'indexed': 0,
                'failed': len(resource_ids),
                'failed_ids': failed_ids
            }
        
    def _extract_parent_id(metadata: Dict[str, Any], solr_id: str) -> str:
        # extract parent document ID from metadata or solr_id
        if 'parent_doc_id' in metadata:
            return metadata['parent_doc_id']
        
        # if solr_id is a chunk ID (contains "-chunk"), extract parent
        if '-chunk' in solr_id:
            return solr_id.rsplit('-chunk', 1)[0]
        
        return solr_id
    
    
    def _aggregate_chunks_by_parent(self, search_results: Dict[str, Any]) -> List[Dict[str, Any]]:        
        # group results by parent document and track matched chunks with their similarity scores
        parent_doc_map = {}
        
        for i in range(len(search_results['documents'])):
            metadata = search_results['metadatas'][i]
            similarity_score = float(search_results['similarity_scores'][i])
            solr_id = metadata.get('solr_id', '')
            
            parent_doc_id = self._extract_parent_id(metadata, solr_id)
            
            if parent_doc_id not in parent_doc_map:
                parent_doc_map[parent_doc_id] = {
                    'matched_chunks': {},
                    'best_similarity': similarity_score,
                    'metadata': metadata.copy()
                }
            
            chunk_identifier = metadata.get('chunk_index', solr_id)
            parent_doc_map[parent_doc_id]['matched_chunks'][chunk_identifier] = similarity_score
            
            if similarity_score > parent_doc_map[parent_doc_id]['best_similarity']:
                parent_doc_map[parent_doc_id]['best_similarity'] = similarity_score
        
        aggregated_docs = []
        for parent_doc_id, parent_data in parent_doc_map.items():
            chunk_data_list = self.vector_db_service.get_chunks_by_parent_id(parent_doc_id)
            
            if not chunk_data_list:
                # fallback if parent id is not set properly
                chunk_data = self.vector_db_service.get_by_solr_id(parent_doc_id)
                if chunk_data:
                    chunk_data_list = [{
                        'document': chunk_data['document'],
                        'metadata': chunk_data['metadata'],
                        'chunk_index': 0
                    }]
            
            if chunk_data_list:
                all_parent_chunks = []
                matched_chunks = parent_data.get('matched_chunks', {})
                
                for chunk_data in chunk_data_list:
                    chunk_index = chunk_data.get('chunk_index', 0)
                    chunk_similarity = matched_chunks.get(chunk_index, matched_chunks.get(chunk_data.get('id', ''), None))
                    
                    all_parent_chunks.append({
                        'content': chunk_data['document'],
                        'chunk_index': chunk_index,
                        'metadata': chunk_data['metadata'],
                        'similarity_score': chunk_similarity,
                        'is_matched': chunk_similarity is not None,
                        'is_first_chunk': chunk_index == 0
                    })
                
                # TODO: check if always is sorted, should be, but for testing just in case sort again
                all_parent_chunks.sort(key=lambda x: x['chunk_index'])
                
                total_chunks = all_parent_chunks[0]['metadata'].get('total_chunks', len(all_parent_chunks))
                
                if len(all_parent_chunks) > 1:
                    combined_content = "\n\n".join([
                        f"[Part {chunk['chunk_index'] + 1}/{len(all_parent_chunks)}]\n{chunk['content']}"
                        for chunk in all_parent_chunks
                    ])
                else:
                    combined_content = all_parent_chunks[0]['content']
                
                aggregated_doc = {
                    'content': combined_content,
                    'metadata': all_parent_chunks[0]['metadata'],
                    'similarity_score': parent_data['best_similarity'],
                    'solr_id': parent_doc_id,
                    'num_chunks': len(all_parent_chunks),
                    'total_chunks_expected': total_chunks,
                    'chunks': all_parent_chunks
                }
                
                aggregated_docs.append(aggregated_doc)
        
        aggregated_docs.sort(key=lambda x: x['similarity_score'], reverse=True)
        
        return aggregated_docs
    
    def _hybrid_search(
        self,
        query_embedding: List[float],
        user_query: str,
        n_results: int,
        offset: int = 0,
        score_threshold: Optional[float] = None,
        metadata_filters: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        vector_results = self.vector_db_service.query(
            query_embedding=query_embedding,
            n_results=Config.HYBRID_VECTOR_RESULTS,
            offset=0
            score_threshold=score_threshold,
            metadata_filters=metadata_filters
        )
        
        bm25_results = self.solr_service.keyword_search(
            query=user_query,
            num_results=Config.HYBRID_BM25_RESULTS,
            query_fields=Config.SOLR_BM25_QUERY_FIELDS
        )
        
        print(f"Hybrid search: {len(vector_results['documents'])} vector chunks, "
              f"{len(bm25_results)} BM25 docs")
        
        if not bm25_results:
            print("BM25 returned no results, using vector-only results")
            start = offset
            end = offset + n_results
            return {
                'documents': vector_results['documents'][start:end],
                'similarity_scores': vector_results['similarity_scores'][start:end],
                'metadatas': vector_results['metadatas'][start:end],
                'ids': vector_results['ids'][start:end],
                'offset': offset,
                'limit': n_results,
                'total_fetched': min(len(vector_results['documents']) - start, n_results)
            }
        
        if not vector_results['documents']:
            print("Vector search returned no results, using BM25-only for chunk retrieval")
        
        parent_best_vector_score = {}
        chunk_to_parent = {}
        parent_to_chunks = {}
        
        for i in range(len(vector_results['documents'])):
            metadata = vector_results['metadatas'][i]
            solr_id = metadata.get('solr_id', '')
            parent_id = self._extract_parent_id(metadata, solr_id)
            
            chunk_to_parent[i] = parent_id
            if parent_id not in parent_to_chunks:
                parent_to_chunks[parent_id] = []
            parent_to_chunks[parent_id].append(i)
            
            score = float(vector_results['similarity_scores'][i])
            if parent_id not in parent_best_vector_score or score > parent_best_vector_score[parent_id]:
                parent_best_vector_score[parent_id] = score
        
        vector_ranked = sorted(
            parent_best_vector_score.keys(),
            key=lambda p: parent_best_vector_score[p],
            reverse=True
        )
        vector_rank_map = {pid: rank for rank, pid in enumerate(vector_ranked, 1)}
        
        bm25_rank_map = {r['doc_id']: rank for rank, r in enumerate(bm25_results, 1)}
        
        k = Config.RRF_K
        all_parent_ids = set(vector_rank_map.keys()) | set(bm25_rank_map.keys())
        
        doc_rrf_scores = {}
        for parent_id in all_parent_ids:
            rrf = 0.0
            if parent_id in vector_rank_map:
                rrf += 1.0 / (k + vector_rank_map[parent_id])
            if parent_id in bm25_rank_map:
                rrf += 1.0 / (k + bm25_rank_map[parent_id])
            doc_rrf_scores[parent_id] = rrf
        
        sorted_parents = sorted(
            doc_rrf_scores.keys(),
            key=lambda p: doc_rrf_scores[p],
            reverse=True
        )
        
        all_documents = []
        all_scores = []
        all_metadatas = []
        all_ids = []
        bm25_only_lookups = 0
        max_bm25_only_lookups = 5
        
        for parent_id in sorted_parents:
            rrf_score = doc_rrf_scores[parent_id]
            
            if parent_id in parent_to_chunks:
                for chunk_idx in parent_to_chunks[parent_id]:
                    all_documents.append(vector_results['documents'][chunk_idx])
                    all_scores.append(rrf_score)
                    all_metadatas.append(vector_results['metadatas'][chunk_idx])
                    all_ids.append(vector_results['ids'][chunk_idx])
            elif bm25_only_lookups < max_bm25_only_lookups:
                bm25_only_lookups += 1
                qdrant_chunks = self.vector_db_service.get_chunks_by_parent_id(parent_id)
                if qdrant_chunks:
                    for chunk in qdrant_chunks[:2]:
                        all_documents.append(chunk['document'])
                        all_scores.append(rrf_score)
                        all_metadatas.append(chunk['metadata'])
                        all_ids.append(chunk['id'])
                else:
                    chunk_data = self.vector_db_service.get_by_solr_id(parent_id)
                    if chunk_data:
                        all_documents.append(chunk_data['document'])
                        all_scores.append(rrf_score)
                        all_metadatas.append(chunk_data['metadata'])
                        all_ids.append(chunk_data['id'])
        
        start = offset
        end = offset + n_results
        
        return {
            'documents': all_documents[start:end],
            'similarity_scores': all_scores[start:end],
            'metadatas': all_metadatas[start:end],
            'ids': all_ids[start:end],
            'offset': offset,
            'limit': n_results,
            'total_fetched': len(all_documents[start:end])
        }
    
    def query(self, user_query: str, page: int = 1, page_size: Optional[int] = None) -> Dict[str, Any]:
        if page_size is None:
            page_size = Config.DEFAULT_PAGE_SIZE
        
        page_size = min(page_size, Config.MAX_PAGE_SIZE)
        
        offset = (page - 1) * page_size
        
        metadata_filters = None
        query_analysis = None
        semantic_query = user_query
        
        use_semantic_ranking = True
        
        if self.enable_metadata_filtering and self.query_analysis_service:
            query_analysis = self.query_analysis_service.analyze_query(user_query)
            
            if query_analysis.get('has_filters', False):
                metadata_filters = query_analysis.get('filters', {})
                semantic_query = query_analysis.get('semantic_query', user_query)
                use_semantic_ranking = query_analysis.get('use_semantic_ranking', True)
                
                print(f"Query analysis detected filters: {metadata_filters}")
                print(f"Semantic query: {semantic_query}")
                print(f"Use semantic ranking: {use_semantic_ranking}")
        
        query_embedding = self.cache_service.get_embedding(semantic_query)
        if query_embedding:
            print(f"Embedding cache hit for: {semantic_query[:50]}...")
        else:
            query_embedding = self.embedding_service.create_embedding(semantic_query)
            if query_embedding:
                self.cache_service.set_embedding(semantic_query, query_embedding)
        
        if not query_embedding:
            return {
                'success': False,
                'response': 'Error creating query embedding',
                'documents': [],
                'query': user_query,
                'error': 'Embedding creation failed',
                'pagination': {
                    'page': page,
                    'page_size': page_size,
                    'total_results': 0,
                    'has_more': False
                }
            }
        
        min_similarity = Config.get_min_similarity_score()
        
        if metadata_filters and not use_semantic_ranking:
            print(f"Using filter-only search (no semantic ranking)")
            search_results = self.vector_db_service.query_by_filter(
                n_results=page_size,
                offset=offset,
                metadata_filters=metadata_filters
            )
            filter_only_search = True
        else:
            filter_only_search = False
            if metadata_filters:
                effective_score_threshold = None
                print(f"Vector search with filters - disabling score threshold (was {min_similarity})")
            else:
                effective_score_threshold = min_similarity
            
            if self.enable_hybrid_search:
                search_results = self._hybrid_search(
                    query_embedding=query_embedding,
                    user_query=semantic_query,
                    n_results=page_size,
                    offset=offset,
                    score_threshold=effective_score_threshold,
                    metadata_filters=metadata_filters
                )
            else:
                search_results = self.vector_db_service.query(
                    query_embedding=query_embedding,
                    n_results=page_size,
                    offset=offset,
                    score_threshold=effective_score_threshold,
                    metadata_filters=metadata_filters
                )
        
        if not search_results['documents']:
            response_data = {
                'success': True,
                'response': "I couldn't find any documents relevant to your query in the repository. Please try rephrasing your question or using different keywords.",
                'documents': [],
                'query': user_query,
                'pagination': {
                    'page': page,
                    'page_size': page_size,
                    'total_results': 0,
                    'has_more': False
                }
            }
            
            if query_analysis:
                response_data['query_analysis'] = query_analysis
            
            return response_data
        
        total_matching_docs = 0
        
        if filter_only_search:
            context_docs = []
            for i in range(len(search_results['documents'])):
                doc_data = {
                    'content': search_results['documents'][i],
                    'metadata': search_results['metadatas'][i],
                    'similarity_score': 1.0,
                    'solr_id': search_results['metadatas'][i].get('solr_id', '')
                }
                context_docs.append(doc_data)
            
            has_more_chunks = search_results.get('has_more', False)
            total_matching_docs = search_results.get('total_matching', len(context_docs))
            print(f"Filter-only: {len(context_docs)} docs, total_matching={total_matching_docs}, has_more={has_more_chunks}")
        elif Config.RETRIEVE_FULL_DOCUMENT:
            context_docs = self._aggregate_chunks_by_parent(search_results)

            # when aggregating fewerer docs is possible than page_size if multiple chunks belong to the same parent so check if search returned full page of chunks
            chunks_returned = len(search_results['documents'])
            has_more_chunks = chunks_returned >= page_size

            total_matching_docs = len(context_docs) if not has_more_chunks else len(context_docs) + 1
            print(f"Aggregation: {chunks_returned} chunks → {len(context_docs)} docs, has_more_chunks={has_more_chunks}")
        else:
            context_docs = []
            for i in range(len(search_results['documents'])):
                similarity_score = float(search_results['similarity_scores'][i])
                
                doc_data = {
                    'content': search_results['documents'][i],
                    'metadata': search_results['metadatas'][i],
                    'similarity_score': similarity_score,
                    'solr_id': search_results['metadatas'][i].get('solr_id', '')
                }
                
                context_docs.append(doc_data)
            
            has_more_chunks = len(context_docs) >= page_size
            total_matching_docs = len(context_docs) if not has_more_chunks else len(context_docs) + 1
        
        if page == 1:
            response = self.openai_service.generate_rag_response(
                query=user_query,
                context_documents=context_docs,
                total_docs_found=total_matching_docs
            )
            
            if not response:
                response_data = {
                    'success': False,
                    'response': 'Error generating response',
                    'documents': context_docs,
                    'query': user_query,
                    'error': 'Response generation failed',
                    'pagination': {
                        'page': page,
                        'page_size': page_size,
                        'total_results': total_matching_docs,
                        'has_more': has_more_chunks
                    }
                }
                
                if query_analysis:
                    response_data['query_analysis'] = query_analysis
                
                return response_data
        else:
            response = f"Showing page {page} of results for your query."
        
        response_data = {
            'success': True,
            'response': response,
            'documents': context_docs,
            'query': user_query,
            'num_docs_found': total_matching_docs,
            'pagination': {
                'page': page,
                'page_size': page_size,
                'total_results': total_matching_docs,
                'has_more': has_more_chunks
            }
        }
        
        if query_analysis:
            response_data['query_analysis'] = query_analysis
        
        return response_data
    
    def get_stats(self) -> Dict[str, Any]:
        return {
            'vector_db_count': self.vector_db_service.get_count(),
            'solr_fields': {
                'all_fields': len(self.solr_service.get_all_field_names())
            }
        }
    
    def reset_index(self) -> Dict[str, Any]:
        success = self.vector_db_service.clear_collection()
        
        return {
            'success': success,
            'message': 'Vector database cleared' if success else 'Failed to clear vector database'
        }

