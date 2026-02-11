from flask import Blueprint, request, jsonify
from services.rag_service import RAGService

api_bp = Blueprint('api', __name__, url_prefix='/api')

rag_service = None
openai_service = None
solr_service = None

def init_rag_service():
    global rag_service
    if rag_service is None:
        rag_service = RAGService()
    return rag_service


@api_bp.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'service': 'DSpace RAG Chatbot'
    }), 200


@api_bp.route('/chat', methods=['POST'])
def chat():
    """
    Main chat endpoint with pagination support
    
    Request body:
    {
        "query": "User's question",
        "page": 1,  // Optional, default 1
        "page_size": 10  // Optional, uses config default
    }
    
    Response:
    {
        "success": true,
        "response": "Generated response",
        "documents": [...],
        "query": "Original query",
        "pagination": {
            "page": 1,
            "page_size": 10,
            "total_results": 10,
            "has_more": true/false
        }
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'query' not in data:
            return jsonify({
                'success': False,
                'error': 'Missing query parameter'
            }), 400
        
        query = data['query']
        
        if not query or not isinstance(query, str) or len(query.strip()) == 0:
            return jsonify({
                'success': False,
                'error': 'Query must be a non-empty string'
            }), 400
        
        page = data.get('page')
        page = 1 if page is None else page
        page_size = data.get('page_size')
        page_size = None if page_size is None else page_size
        
        if not isinstance(page, int) or page < 1:
            return jsonify({
                'success': False,
                'error': 'Page must be a positive integer'
            }), 400
        
        if page_size is not None:
            if not isinstance(page_size, int) or page_size < 1:
                return jsonify({
                    'success': False,
                    'error': 'Page size must be a positive integer'
                }), 400
        
        service = init_rag_service()
        result = service.query(query, page=page, page_size=page_size)

        # Remove internal fields before returning to Java to maintain API contract
        result.pop('query_analysis', None)
        if 'documents' in result:
            for doc in result['documents']:
                doc.pop('chunks', None)
                
        return jsonify(result), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Internal server error: {str(e)}'
        }), 500


@api_bp.route('/index', methods=['POST'])
def index_documents():
    """
    Index all documents from Solr into vector database
    
    Request body (optional):
    {
        "max_docs": 100,     // Maximum number of documents to index
        "batch_size": 100,   // Documents per batch
        "clear_first": true  // Clear vector DB before indexing
    }
    
    Response:
    {
        "success": true,
        "message": "Indexed N documents",
        "indexed": N,
        "failed": M,
        "total_in_db": X
    }
    """
    try:
        data = request.get_json() or {}
        max_docs = data.get('max_docs', None)
        batch_size = data.get('batch_size', None)
        clear_first = data.get('clear_first', False)
        
        if max_docs is not None:
            try:
                max_docs = int(max_docs)
                if max_docs <= 0:
                    return jsonify({
                        'success': False,
                        'error': 'max_docs must be a positive integer'
                    }), 400
            except (ValueError, TypeError):
                return jsonify({
                    'success': False,
                    'error': 'max_docs must be an integer'
                }), 400
        
        if batch_size is not None:
            try:
                batch_size = int(batch_size)
                if batch_size <= 0:
                    return jsonify({
                        'success': False,
                        'error': 'batch_size must be a positive integer'
                    }), 400
            except (ValueError, TypeError):
                return jsonify({
                    'success': False,
                    'error': 'batch_size must be an integer'
                }), 400
        else:
            batch_size = 100
        
        if clear_first is not None and not isinstance(clear_first, bool):
            return jsonify({
                'success': False,
                'error': 'clear_first must be a boolean'
            }), 400
        if clear_first is None:
            clear_first = False
        
        service = init_rag_service()
        result = service.index_all_documents(
            max_docs=max_docs,
            batch_size=batch_size,
            clear_first=clear_first
        )
        
        return jsonify(result), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Internal server error: {str(e)}'
        }), 500


@api_bp.route('/index-by-id', methods=['POST'])
def index_by_resource_ids():
    """
    Index specific documents by their search.resourceid from Solr
    
    Request body:
    {
        "resource_ids": "single_id"  // Single resource ID
        // OR
        "resource_ids": ["id1", "id2", "id3"]  // List of resource IDs
    }
    
    Response:
    {
        "success": true,
        "message": "Indexed N out of M documents",
        "indexed": N,
        "failed": M,
        "failed_ids": [...],
        "total_in_db": X
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'resource_ids' not in data:
            return jsonify({
                'success': False,
                'error': 'Missing resource_ids parameter'
            }), 400
        
        resource_ids = data['resource_ids']
        
        if isinstance(resource_ids, str):
            if not resource_ids.strip():
                return jsonify({
                    'success': False,
                    'error': 'resource_ids must not be empty'
                }), 400
        elif isinstance(resource_ids, list):
            if not resource_ids:
                return jsonify({
                    'success': False,
                    'error': 'resource_ids list must not be empty'
                }), 400

            if not all(isinstance(rid, str) for rid in resource_ids):
                return jsonify({
                    'success': False,
                    'error': 'All resource_ids must be strings'
                }), 400
        else:
            return jsonify({
                'success': False,
                'error': 'resource_ids must be a string or list of strings'
            }), 400
        
        service = init_rag_service()
        result = service.index_by_resource_ids(resource_ids)
        
        return jsonify(result), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Internal server error: {str(e)}'
        }), 500


@api_bp.route('/stats', methods=['GET'])
def get_stats():
    """
    Get statistics about the RAG system
    
    Response:
    {
        "vector_db_count": N,
        "solr_fields": {...}
    }
    """
    try:
        service = init_rag_service()
        result = service.get_stats()
        
        return jsonify(result), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Internal server error: {str(e)}'
        }), 500


@api_bp.route('/reset', methods=['POST'])
def reset_index():
    """
    Clear all documents from the vector database
    """
    try:
        service = init_rag_service()
        result = service.reset_index()
        
        return jsonify(result), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Internal server error: {str(e)}'
        }), 500
