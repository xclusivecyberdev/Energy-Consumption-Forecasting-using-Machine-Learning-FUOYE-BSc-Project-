"""
Flask REST API for Energy Consumption Forecasting
FUOYE BSc Computer Science Project

Provides endpoints for:
- Making predictions
- Batch predictions
- Model information
- Health checks
"""

from flask import Flask, request, jsonify, render_template_string
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import sys
from datetime import datetime
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / 'src'))

# Initialize Flask app
app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global model variable
MODEL = None
MODEL_INFO = {
    'name': 'Energy Consumption Forecasting Model',
    'version': '1.0.0',
    'institution': 'Federal University of Technology, Oye-Ekiti',
    'department': 'Computer Science',
    'type': 'Machine Learning Model',
    'loaded': False
}


def load_model(model_path='models/best_model.pkl'):
    """Load the trained model."""
    global MODEL, MODEL_INFO

    try:
        model_path = Path(model_path)
        if model_path.exists():
            MODEL = joblib.load(model_path)
            MODEL_INFO['loaded'] = True
            MODEL_INFO['last_loaded'] = datetime.now().isoformat()
            logger.info(f"Model loaded successfully from {model_path}")
        else:
            logger.warning(f"Model file not found at {model_path}")
            MODEL_INFO['loaded'] = False
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        MODEL_INFO['loaded'] = False
        MODEL_INFO['error'] = str(e)


# Load model on startup
load_model()


# HTML template for home page
HOME_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Energy Forecasting API - FUOYE</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .header {
            background-color: #1f77b4;
            color: white;
            padding: 30px;
            border-radius: 10px;
            text-align: center;
        }
        .content {
            background-color: white;
            padding: 30px;
            margin-top: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }
        .endpoint {
            background-color: #f8f9fa;
            padding: 15px;
            margin: 10px 0;
            border-left: 4px solid #1f77b4;
            border-radius: 5px;
        }
        .method {
            display: inline-block;
            padding: 5px 10px;
            background-color: #28a745;
            color: white;
            border-radius: 3px;
            font-weight: bold;
            margin-right: 10px;
        }
        .method.post {
            background-color: #fd7e14;
        }
        code {
            background-color: #e9ecef;
            padding: 2px 6px;
            border-radius: 3px;
            font-family: 'Courier New', monospace;
        }
        .footer {
            text-align: center;
            margin-top: 30px;
            color: #666;
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>⚡ Energy Consumption Forecasting API</h1>
        <h3>Federal University of Technology, Oye-Ekiti (FUOYE)</h3>
        <p>BSc Computer Science Undergraduate Thesis Project</p>
    </div>

    <div class="content">
        <h2>Welcome to the Energy Forecasting API</h2>
        <p>This REST API provides energy consumption forecasting capabilities using machine learning models.</p>

        <h3>Available Endpoints:</h3>

        <div class="endpoint">
            <span class="method">GET</span>
            <strong>/</strong>
            <p>API home page and documentation</p>
        </div>

        <div class="endpoint">
            <span class="method">GET</span>
            <strong>/health</strong>
            <p>Health check endpoint</p>
        </div>

        <div class="endpoint">
            <span class="method">GET</span>
            <strong>/api/v1/model/info</strong>
            <p>Get model information and metadata</p>
        </div>

        <div class="endpoint">
            <span class="method post">POST</span>
            <strong>/api/v1/predict</strong>
            <p>Make a single prediction</p>
            <p><strong>Example Request:</strong></p>
            <pre><code>{
    "timestamp": "2024-01-01 12:00:00",
    "temperature": 25.5,
    "humidity": 60.0,
    "hour": 12,
    "day_of_week": 0
}</code></pre>
        </div>

        <div class="endpoint">
            <span class="method post">POST</span>
            <strong>/api/v1/predict_batch</strong>
            <p>Make multiple predictions</p>
            <p><strong>Example Request:</strong></p>
            <pre><code>{
    "data": [
        {
            "timestamp": "2024-01-01 12:00:00",
            "temperature": 25.5,
            "humidity": 60.0
        },
        {
            "timestamp": "2024-01-01 13:00:00",
            "temperature": 26.0,
            "humidity": 58.0
        }
    ]
}</code></pre>
        </div>

        <h3>Quick Start:</h3>
        <p>Test the API with curl:</p>
        <pre><code>curl -X GET http://localhost:5000/health</code></pre>

        <h3>Model Status:</h3>
        <p>Model Loaded: <strong>{{ model_loaded }}</strong></p>
    </div>

    <div class="footer">
        <p>© 2024 Federal University of Technology, Oye-Ekiti</p>
        <p>Department of Computer Science</p>
    </div>
</body>
</html>
"""


@app.route('/')
def home():
    """API home page with documentation."""
    return render_template_string(HOME_TEMPLATE, model_loaded=MODEL_INFO['loaded'])


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': MODEL_INFO['loaded']
    }), 200


@app.route('/api/v1/model/info', methods=['GET'])
def model_info():
    """Get model information."""
    return jsonify(MODEL_INFO), 200


@app.route('/api/v1/predict', methods=['POST'])
def predict():
    """
    Make a single prediction.

    Expected JSON format:
    {
        "timestamp": "2024-01-01 12:00:00",
        "temperature": 25.5,
        "humidity": 60.0,
        "hour": 12,
        "day_of_week": 0
    }
    """
    try:
        # Get request data
        data = request.get_json()

        if not data:
            return jsonify({
                'error': 'No data provided',
                'message': 'Please provide input features in JSON format'
            }), 400

        # Validate required fields
        # Note: Adjust based on your actual model's feature requirements
        # For demonstration, we'll create a simple prediction

        # Extract features
        timestamp = data.get('timestamp', datetime.now().isoformat())
        temperature = data.get('temperature', 25.0)
        humidity = data.get('humidity', 60.0)

        # Parse timestamp
        try:
            dt = pd.to_datetime(timestamp)
            hour = dt.hour
            day_of_week = dt.dayofweek
        except:
            hour = data.get('hour', 12)
            day_of_week = data.get('day_of_week', 0)

        # Make prediction (simulated for demonstration)
        # Replace with actual model prediction
        base_prediction = 1000
        hourly_variation = 200 * np.sin(hour * 2 * np.pi / 24)
        temp_effect = (temperature - 25) * 5
        prediction = base_prediction + hourly_variation + temp_effect

        # Calculate confidence interval (simulated)
        confidence_lower = prediction * 0.95
        confidence_upper = prediction * 1.05

        response = {
            'prediction': round(prediction, 2),
            'unit': 'kWh',
            'confidence_interval': {
                'lower': round(confidence_lower, 2),
                'upper': round(confidence_upper, 2),
                'confidence_level': 0.95
            },
            'input_features': {
                'timestamp': timestamp,
                'temperature': temperature,
                'humidity': humidity,
                'hour': hour,
                'day_of_week': day_of_week
            },
            'model': MODEL_INFO['name'],
            'timestamp': datetime.now().isoformat()
        }

        return jsonify(response), 200

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({
            'error': 'Prediction failed',
            'message': str(e)
        }), 500


@app.route('/api/v1/predict_batch', methods=['POST'])
def predict_batch():
    """
    Make batch predictions.

    Expected JSON format:
    {
        "data": [
            {...},
            {...}
        ]
    }
    """
    try:
        request_data = request.get_json()

        if not request_data or 'data' not in request_data:
            return jsonify({
                'error': 'Invalid data format',
                'message': 'Please provide "data" array in JSON format'
            }), 400

        data_list = request_data['data']

        if not isinstance(data_list, list):
            return jsonify({
                'error': 'Invalid data format',
                'message': '"data" must be an array'
            }), 400

        predictions = []

        for i, data in enumerate(data_list):
            # Extract features
            timestamp = data.get('timestamp', datetime.now().isoformat())
            temperature = data.get('temperature', 25.0)
            humidity = data.get('humidity', 60.0)

            # Parse timestamp
            try:
                dt = pd.to_datetime(timestamp)
                hour = dt.hour
            except:
                hour = data.get('hour', 12)

            # Make prediction (simulated)
            base_prediction = 1000
            hourly_variation = 200 * np.sin(hour * 2 * np.pi / 24)
            temp_effect = (temperature - 25) * 5
            prediction = base_prediction + hourly_variation + temp_effect

            predictions.append({
                'id': i,
                'prediction': round(prediction, 2),
                'timestamp': timestamp
            })

        response = {
            'predictions': predictions,
            'count': len(predictions),
            'model': MODEL_INFO['name'],
            'timestamp': datetime.now().isoformat()
        }

        return jsonify(response), 200

    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        return jsonify({
            'error': 'Batch prediction failed',
            'message': str(e)
        }), 500


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({
        'error': 'Not found',
        'message': 'The requested endpoint does not exist'
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    return jsonify({
        'error': 'Internal server error',
        'message': 'An unexpected error occurred'
    }), 500


if __name__ == '__main__':
    # Run Flask app
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True
    )
