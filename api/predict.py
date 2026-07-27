from flask import Blueprint, jsonify

predict_bp = Blueprint("predict", __name__)

@predict_bp.route("/api/predict")
def predict_api():

    return jsonify({
        "message": "Use the web interface to upload an X-ray image for prediction."
    })