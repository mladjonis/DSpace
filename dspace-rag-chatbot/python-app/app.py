from flask import Flask
# from flask_cors import CORS
from api.routes import api_bp
from config import Config
import sys


def create_app():
    app = Flask(__name__)
    
    # CORS(app)
    
    app.register_blueprint(api_bp)
    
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
                'stats': '/api/stats',
                'reset': '/api/reset',
            }
        }
    
    return app


if __name__ == '__main__':
    try:
        Config.validate()
    except ValueError as e:
        print(f"Configuration error: {e}")
        sys.exit(1)
    
    app = create_app()
    app.run(
        host=Config.FLASK_HOST,
        port=Config.FLASK_PORT,
        debug=Config.FLASK_DEBUG
    )

