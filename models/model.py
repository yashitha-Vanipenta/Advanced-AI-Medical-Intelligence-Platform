import torch
import torch.nn as nn
from torchvision import models


class ChestXRayModel(nn.Module):
    """
    ResNet50 Transfer Learning Model
    """

    def __init__(self, num_classes=2):
        super().__init__()

        # Load pretrained ResNet50
        self.model = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT
        )

        # Freeze all layers
        for param in self.model.parameters():
            param.requires_grad = False

        # Fine-tune last residual block
        for param in self.model.layer4.parameters():
            param.requires_grad = True

        # Replace classification head
        in_features = self.model.fc.in_features

        self.model.fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),

            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.model(x)


def build_model(num_classes=2):
    return ChestXRayModel(num_classes)


def get_device():
    """
    Select GPU if available, else CPU.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":

    device = get_device()

    model = build_model()

    model = model.to(device)

    print("=" * 60)
    print(model)
    print("=" * 60)
    print("Device :", device)
    print("Model Loaded Successfully")