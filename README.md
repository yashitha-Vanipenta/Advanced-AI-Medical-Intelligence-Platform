# Advanced AI Medical Intelligence Platform

## Overview

The Advanced AI Medical Intelligence Platform is an end-to-end AI application for automated chest X-ray analysis. The system predicts whether an X-ray is Normal, Bacterial Pneumonia, or Viral Pneumonia using a Deep Learning model, explains the prediction with Grad-CAM, generates an AI medical report, stores prediction history in SQLite, and provides a Flask web interface along with REST APIs.

---

## Features

- Chest X-ray Disease Classification
- Three-class Prediction
  - Normal
  - Bacterial Pneumonia
  - Viral Pneumonia
- Explainable AI using Grad-CAM
- AI-generated Medical Report
- SQLite Database for Prediction History
- Flask Web Application
- REST APIs
- Upload and Analyze Chest X-rays

---

## Technologies Used

- Python
- Flask
- PyTorch
- Torchvision
- OpenCV
- Pillow
- NumPy
- SQLite
- HTML
- CSS

---

## Project Structure

```
Advanced-AI-Medical-Intelligence-Platform/

│── app.py
│── requirements.txt
│── Dockerfile
│── README.md

├── dataset/
├── database/
├── gradcam/
├── llm/
├── models/
├── outputs/
├── static/
├── templates/
├── uploads/
```

---

## Dataset

Chest X-ray Dataset

Classes:

- NORMAL
- BACTERIA_PNEUMONIA
- VIRUS_PNEUMONIA

---

## Deep Learning Model

- Transfer Learning
- ResNet50
- CrossEntropyLoss
- Adam Optimizer
- Data Augmentation
- Early Stopping

---

## Explainable AI

Grad-CAM is used to visualize the important regions responsible for model prediction.

Generated heatmaps are stored in:

outputs/heatmaps/

---

## AI Medical Report

The application automatically generates:

- Findings
- Impression
- Recommendation

---

## Database

SQLite database stores:

- Image Name
- Prediction
- Confidence
- Report
- Date & Time

---

## REST APIs

### Predict

POST

/api/predict

### Prediction History

GET

/api/history

### Health Check

GET

/api/health

---

## Run Project

Install dependencies

```bash
pip install -r requirements.txt
```

Run Flask

```bash
python app.py
```

Open browser

```
http://127.0.0.1:5000
```

---

## Outputs

- Disease Prediction
- Confidence Score
- Grad-CAM Heatmap
- AI Medical Report
- Prediction History

---

## Future Improvements

- More diseases
- Better model accuracy
- Cloud Deployment
- Authentication
- PDF report download

---

## Author

Yashitha Reddy