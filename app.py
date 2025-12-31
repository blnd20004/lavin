"""
AI Text Humanizer - Flask API
A free, offline text humanization service using local NLP models
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import logging
from humanizer import TextHumanizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for API access

# Initialize the humanizer (lazy loading)
humanizer = None


def get_humanizer():
    """Lazy load the humanizer to speed up startup"""
    global humanizer
    if humanizer is None:
        logger.info("Initializing Text Humanizer...")
        humanizer = TextHumanizer()
        logger.info("Text Humanizer ready!")
    return humanizer


@app.route('/')
def home():
    """Serve the main page"""
    return render_template('index.html')


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'AI Text Humanizer',
        'version': '1.0.0'
    })


@app.route('/api/humanize', methods=['POST'])
def humanize_text():
    """
    Main endpoint to humanize AI-generated text

    Request JSON:
    {
        "text": "Your AI-generated text here",
        "intensity": "medium"  # optional: low, medium, high
    }

    Response JSON:
    {
        "success": true,
        "original_text": "...",
        "humanized_text": "...",
        "stats": {
            "original_length": 100,
            "humanized_length": 105,
            "changes_made": 15
        }
    }
    """
    try:
        # Get request data
        data = request.get_json()

        if not data or 'text' not in data:
            return jsonify({
                'success': False,
                'error': 'No text provided. Please include "text" in your request.'
            }), 400

        original_text = data['text']
        intensity = data.get('intensity', 'medium')  # low, medium, high

        # Validate input
        if not original_text or len(original_text.strip()) == 0:
            return jsonify({
                'success': False,
                'error': 'Text cannot be empty'
            }), 400

        if len(original_text) > 5000:
            return jsonify({
                'success': False,
                'error': 'Text too long. Maximum 5000 characters.'
            }), 400

        # Validate intensity
        if intensity not in ['low', 'medium', 'high']:
            intensity = 'medium'

        logger.info(f"Processing text of length {len(original_text)} with intensity '{intensity}'")

        # Get humanizer and process with tracking
        h = get_humanizer()
        humanized_text, changes = h.humanize_with_tracking(original_text, intensity=intensity)

        # Calculate stats
        stats = {
            'original_length': len(original_text),
            'humanized_length': len(humanized_text),
            'original_words': len(original_text.split()),
            'humanized_words': len(humanized_text.split()),
            'changes_made': len(changes)
        }

        return jsonify({
            'success': True,
            'original_text': original_text,
            'humanized_text': humanized_text,
            'intensity': intensity,
            'stats': stats,
            'changes': changes
        })

    except Exception as e:
        logger.error(f"Error processing request: {str(e)}", exc_info=True)
        return jsonify({
            'success': False,
            'error': f'Internal server error: {str(e)}'
        }), 500


@app.route('/api/batch', methods=['POST'])
def batch_humanize():
    """
    Batch endpoint to humanize multiple texts at once

    Request JSON:
    {
        "texts": ["text1", "text2", "text3"],
        "intensity": "medium"
    }
    """
    try:
        data = request.get_json()

        if not data or 'texts' not in data:
            return jsonify({
                'success': False,
                'error': 'No texts provided. Please include "texts" array in your request.'
            }), 400

        texts = data['texts']
        intensity = data.get('intensity', 'medium')

        if not isinstance(texts, list):
            return jsonify({
                'success': False,
                'error': 'texts must be an array'
            }), 400

        if len(texts) > 10:
            return jsonify({
                'success': False,
                'error': 'Maximum 10 texts per batch request'
            }), 400

        h = get_humanizer()
        results = []

        for i, text in enumerate(texts):
            if len(text) > 5000:
                results.append({
                    'success': False,
                    'error': f'Text {i+1} too long (max 5000 characters)'
                })
            else:
                humanized = h.humanize(text, intensity=intensity)
                results.append({
                    'success': True,
                    'original_text': text,
                    'humanized_text': humanized
                })

        return jsonify({
            'success': True,
            'results': results,
            'total': len(texts)
        })

    except Exception as e:
        logger.error(f"Error in batch processing: {str(e)}", exc_info=True)
        return jsonify({
            'success': False,
            'error': f'Internal server error: {str(e)}'
        }), 500


if __name__ == '__main__':
    print("\n" + "="*60)
    print("  AI TEXT HUMANIZER - Free & Unlimited")
    print("="*60)
    print("\nStarting server...")
    print("\nOnce started, access the API at:")
    print("  - Web Interface: http://localhost:5000")
    print("  - API Endpoint: http://localhost:5000/api/humanize")
    print("\nPress CTRL+C to stop the server")
    print("="*60 + "\n")

    app.run(debug=True, host='0.0.0.0', port=5000)
