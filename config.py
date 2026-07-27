import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_SIZE = 224

BATCH_SIZE = 32

MODEL_PATH = "models/best_model.pth"

DATABASE = "database/medical_history.db"

UPLOAD_FOLDER = "uploads"

HEATMAP_FOLDER = "outputs/heatmaps"
ALLOWED_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg"
}