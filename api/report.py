from flask import Blueprint, jsonify
from llm.report_generator import generate_report

report_bp = Blueprint("report", __name__)

@report_bp.route("/api/report/<prediction>/<confidence>")
def report_api(prediction, confidence):

    report = generate_report(
        prediction,
        float(confidence)
    )

    return jsonify({
        "report": report
    })