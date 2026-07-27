from llm.prompts import SYSTEM_PROMPT


def generate_report(prediction, confidence):

    if prediction == "NORMAL":

        findings = (
            "Chest X-ray appears within normal limits. "
            "No obvious radiographic evidence of pneumonia is detected."
        )

        impression = (
            "The AI model predicts a normal chest X-ray."
        )

        recommendation = (
            "Continue routine clinical follow-up if symptoms persist. "
            "This AI prediction should assist, not replace, a physician's diagnosis."
        )

    elif prediction == "BACTERIA_PNEUMONIA":

        findings = (
            "Chest X-ray demonstrates radiographic features "
            "suggestive of bacterial pneumonia."
        )

        impression = (
            "The AI model predicts bacterial pneumonia."
        )

        recommendation = (
            "Clinical correlation is recommended. Consider antibiotic "
            "therapy if confirmed by a healthcare professional. "
            "This AI prediction should assist, not replace, a physician's diagnosis."
        )

    elif prediction == "VIRUS_PNEUMONIA":

        findings = (
            "Chest X-ray demonstrates imaging features "
            "consistent with viral pneumonia."
        )

        impression = (
            "The AI model predicts viral pneumonia."
        )

        recommendation = (
            "Clinical correlation is advised. Supportive treatment may be "
            "required depending on the patient's condition. "
            "This AI prediction should assist, not replace, a physician's diagnosis."
        )

    else:

        findings = "Unable to determine findings."

        impression = "Prediction unavailable."

        recommendation = (
            "Consult a qualified healthcare professional."
        )

    report = f"""
========================================

AI MEDICAL REPORT

Prediction : {prediction.replace("_", " ")}

Confidence : {confidence:.2f}%

----------------------------------------

Findings

{findings}

----------------------------------------

Impression

{impression}

----------------------------------------

Recommendation

{recommendation}

========================================
"""

    return report


if __name__ == "__main__":

    report = generate_report(
        "BACTERIA_PNEUMONIA",
        98.42
    )

    print(report)