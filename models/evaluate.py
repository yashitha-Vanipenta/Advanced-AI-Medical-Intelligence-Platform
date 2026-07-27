import torch
from sklearn.metrics import classification_report, confusion_matrix

from models.model import build_model, get_device
from models.dataset import get_dataloaders


device = get_device()

# Load test data
_, _, test_loader, class_names = get_dataloaders()


# Load model
model = build_model(
    num_classes=len(class_names)
)

model.load_state_dict(
    torch.load(
        "models/best_model.pth",
        map_location=device
    )
)

model.to(device)
model.eval()


all_predictions = []
all_labels = []


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


print("Classes:")
print(class_names)


print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=class_names
    )
)


print("\nConfusion Matrix:")

print(
    confusion_matrix(
        all_labels,
        all_predictions
    )
)