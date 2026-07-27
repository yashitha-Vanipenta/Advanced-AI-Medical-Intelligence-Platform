from flask import Blueprint, jsonify
from database.models import get_predictions

history_bp = Blueprint("history", __name__)

@history_bp.route("/api/history")
def history_api():

    data = get_predictions()

    result = []

    for row in data:
        result.append({
            "image": row[0],
            "prediction": row[1],
            "confidence": row[2],
            "date": row[3]
        })

    return jsonify(result)