import logging
import sys
from flask import Flask, jsonify
# from flask_cors import CORS
from api.routes import api_bp
from config import AppConfig, get_config
from services.container import ServiceContainer
from services.rag_service import RAGService
from utils.exceptions import RAGError
from utils.logging_setup import configure_logging

logger = logging.getLogger(__name__)

def _register_error_handlers(app: Flask) -> None:
    @app.errorhandler(RAGError)
    def handle_rag_error(e: RAGError):
        logger.warning("Domain error: %s", e, exc_info=True)
        return jsonify(e.to_dict()), e.http_status

    @app.errorhandler(Exception)
    def handle_unexpected(e: Exception):
        logger.exception("Unhandled exception")
        return (
            jsonify({
                "success": False,
                "error": "Internal server error",
                "error_code": "internal_error",
            }),
            500,
        )


def create_app(config: AppConfig | None = None) -> Flask:
    config = config or get_config()

    configure_logging(
        config.flask.log_level,
        debug=config.flask.debug,
        log_file=config.flask.log_file,
        log_max_bytes=config.flask.log_max_bytes,
        log_backup_count=config.flask.log_backup_count,
    )

    try:
        config.validate()
    except ValueError as exc:
        logger.error("Configuration error: %s", exc)
        raise

    container = ServiceContainer.build(config=config)
    rag_service = RAGService(container=container)

    app = Flask(__name__)
    app.extensions["rag_container"] = container
    app.extensions["rag_service"] = rag_service
    app.config["APP_CONFIG"] = config

    # CORS(app)

    app.register_blueprint(api_bp)
    _register_error_handlers(app)

    @app.route('/')
    def index():
        return {
            'service': 'DSpace RAG Chatbot API',
            'version': '1.0.0',
            'endpoints': {
                'health': '/api/health',
                'chat': '/api/chat',
                'index': '/api/index',
                'index-by-id': '/api/index-by-id',
                'index-delta': '/api/index-delta',
                'stats': '/api/stats',
                'reset': '/api/reset',
            }
        }

    return app


if __name__ == '__main__':
    config = get_config()

    try:
        app = create_app(config)
    except ValueError as e:
        sys.stderr.write(f"Configuration error: {e}\n")
        sys.exit(1)

    if not config.flask.debug:
        sys.stderr.write(
            "For production, use:  gunicorn -w 2 -k gthread --threads 4 "
            "'app:create_app()'\n"
        )
        sys.exit(2)

    app.run(
        host=config.flask.host,
        port=config.flask.port,
        debug=True,
    )

