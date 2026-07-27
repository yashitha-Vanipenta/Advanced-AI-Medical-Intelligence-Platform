import os
import cv2
import numpy as np
import torch
from PIL import Image

from torchvision import transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from models.model import build_model, get_device
from models.dataset import get_dataloaders


MODEL_PATH = "models/best_model.pth"

device = get_device()

_, _, _, class_names = get_dataloaders()

model = build_model(num_classes=len(class_names))

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.to(device)
model.eval()


target_layers = [model.model.layer4[-1]]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])


def generate_gradcam(image_path):

    image = Image.open(image_path).convert("RGB")

    image = image.resize((224,224))

    rgb_img = np.array(image).astype(np.float32) / 255.0

    input_tensor = transform(image).unsqueeze(0).to(device)

    cam = GradCAM(
        model=model,
        target_layers=target_layers
    )

    grayscale_cam = cam(
        input_tensor=input_tensor
    )[0]

    visualization = show_cam_on_image(
        rgb_img,
        grayscale_cam,
        use_rgb=True
    )

    os.makedirs(
        "outputs/heatmaps",
        exist_ok=True
    )

    output_path = os.path.join(
        "outputs/heatmaps",
        os.path.basename(image_path)
    )

    cv2.imwrite(
        output_path,
        cv2.cvtColor(
            visualization,
            cv2.COLOR_RGB2BGR
        )
    )

    print("Heatmap saved at:")
    print(output_path)

    return output_path


if __name__ == "__main__":

    image_path = input("Enter image path: ")

    generate_gradcam(image_path)