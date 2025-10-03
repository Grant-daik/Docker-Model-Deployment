# Opean a pyfile for this
# Employee Attrition Prediction API

import os
from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Loading the trained RandomForest model
model = joblib.load("random_forest_attrition.joblib")

# Get expected number of features from model
# print(model.n_features_in_)
expected_features = model.n_features_in_

@app.route('/health', methods=['GET'])
def health_check():
    try:       
        if model is None:
            return jsonify({'status': 'unhealthy', 'reason': 'Model not loaded'}), 500
        
        else:
            return jsonify({'status': 'healthy'}), 200

    except Exception as e:
        return jsonify({'status': 'unhealthy', 'reason': str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Getting data from request app
        data = request.get_json()

        # Validating the input
        if 'features' not in data:
            return jsonify({'error': 'Missing features'}), 400
        else:
            features = np.array(data['features'])

        # If it's a single row (1D), reshape
        if features.ndim == 1:
            features = features.reshape(1, -1)

        # Check feature count
        if features.shape[1] != expected_features:
            return jsonify({
                'error': f'Feature count mismatch. Expected {expected_features}, got {features.shape[1]}'
            }), 400

        # Making predictions
        predictions = model.predict(features)
        probabilities = model.predict_proba(features).max(axis=1)  # optional

        return jsonify({
            'predictions': predictions.tolist(),
            'confidences': probabilities.tolist()
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

# if __name__ == '__main__':
#    app.run(debug=True)

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))  # fallback to 5000 locally
    app.run(host="0.0.0.0", port=port, debug=True)