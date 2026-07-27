from flask import (
    Flask,
    render_template,
    request,
    send_from_directory,
    jsonify
)

import os

from models.predict import predict_image
from gradcam.gradcam import generate_gradcam
from llm.report_generator import generate_report
from database.models import add_prediction, get_predictions

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
HEATMAP_FOLDER = "outputs/heatmaps"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(HEATMAP_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return "No image uploaded"

    file = request.files["image"]

    if file.filename == "":
        return "No file selected"

    filepath = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    file.save(filepath)

    prediction, confidence = predict_image(filepath)

    heatmap_path = generate_gradcam(filepath)

    report = generate_report(
        prediction,
        confidence
    )

    add_prediction(
        file.filename,
        prediction,
        confidence,
        report
    )

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=round(confidence, 2),
        report=report,
        image=file.filename,
        heatmap=os.path.basename(heatmap_path)
    )


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(
        UPLOAD_FOLDER,
        filename
    )


@app.route("/heatmaps/<filename>")
def heatmap_file(filename):
    return send_from_directory(
        HEATMAP_FOLDER,
        filename
    )


@app.route("/history")
def history():

    data = get_predictions()

    return render_template(
        "history.html",
        predictions=data
    )


# ===========================
# REST API
# ===========================

@app.route("/api/health")
def api_health():

    return jsonify({
        "status": "success",
        "message": "API Running"
    })


@app.route("/api/history")
def api_history():

    data = get_predictions()

    history = []

    for row in data:

        history.append({

            "image_name": row[1],
            "prediction": row[2],
            "confidence": row[3],
            "report": row[4],
            "created_at": row[5]

        })

    return jsonify(history)


@app.route("/api/predict", methods=["POST"])
def api_predict():

    if "image" not in request.files:
        return jsonify({
            "error": "No image uploaded"
        }), 400

    file = request.files["image"]

    filepath = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    file.save(filepath)

    prediction, confidence = predict_image(filepath)

    heatmap_path = generate_gradcam(filepath)

    report = generate_report(
        prediction,
        confidence
    )

    add_prediction(
        file.filename,
        prediction,
        confidence,
        report
    )

    return jsonify({

        "prediction": prediction,

        "confidence": round(confidence, 2),

        "report": report,

        "heatmap": os.path.basename(heatmap_path)

    })


if __name__ == "__main__":
    app.run(debug=True)