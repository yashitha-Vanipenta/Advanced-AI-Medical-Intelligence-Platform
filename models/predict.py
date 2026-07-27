import torch
from PIL import Image
from torchvision import transforms

from models.model import build_model, get_device
from models.dataset import get_dataloaders


MODEL_PATH = "models/best_model.pth"

device = get_device()

# Get class names
_, _, _, class_names = get_dataloaders()

# Load model
model = build_model(num_classes=len(class_names))

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.to(device)
model.eval()


# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0)

    image = image.to(device)

    with torch.no_grad():

        outputs = model(image)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted = torch.max(
            probabilities,
            1
        )

    predicted_class = class_names[predicted.item()]

    confidence = confidence.item() * 100

    return predicted_class, confidence


if __name__ == "__main__":

    image_path = input("Enter image path: ")

    prediction, confidence = predict_image(image_path)

    print("\nPrediction")
    print("----------------------------")
    print(f"Disease : {prediction.replace('_', ' ')}")
    print(f"Confidence : {confidence:.2f}%")