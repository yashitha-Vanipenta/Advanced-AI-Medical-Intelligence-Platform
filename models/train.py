import os
import copy
import time

import torch
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm

from models.dataset import get_dataloaders
from models.model import build_model, get_device


# =====================================================
# Configuration
# =====================================================

NUM_EPOCHS = 15
LEARNING_RATE = 1e-4
EARLY_STOPPING_PATIENCE = 5

MODEL_SAVE_PATH = "models/best_model.pth"

os.makedirs("models", exist_ok=True)


# =====================================================
# Device
# =====================================================

device = get_device()


# =====================================================
# Load Dataset
# =====================================================

train_loader, val_loader, test_loader, class_names = get_dataloaders()


# =====================================================
# Build Model
# =====================================================

model = build_model(num_classes=len(class_names))
model = model.to(device)


# =====================================================
# Loss Function (Class Weighted)
# =====================================================

class_weights = torch.tensor(
    [11.3, 2.7, 1.0],
    dtype=torch.float32
).to(device)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

# =====================================================
# Optimizer
# =====================================================

optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE
)


# =====================================================
# Learning Rate Scheduler
# =====================================================

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)


# =====================================================
# Training History
# =====================================================

history = {
    "train_loss": [],
    "val_loss": [],
    "train_acc": [],
    "val_acc": []
}


best_accuracy = 0.0
best_model_weights = copy.deepcopy(model.state_dict())

epochs_without_improvement = 0


# =====================================================
# Helper Function
# =====================================================

def calculate_accuracy(outputs, labels):

    _, predictions = torch.max(outputs, 1)

    correct = (predictions == labels).sum().item()

    accuracy = correct / labels.size(0)

    return accuracy

# =====================================================
# Train One Epoch
# =====================================================

def train_one_epoch():

    model.train()

    running_loss = 0.0
    running_accuracy = 0.0

    progress_bar = tqdm(
        train_loader,
        desc="Training",
        leave=False
    )

    for images, labels in progress_bar:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        accuracy = calculate_accuracy(outputs, labels)

        running_loss += loss.item()

        running_accuracy += accuracy

        progress_bar.set_postfix({
            "Loss": f"{loss.item():.4f}",
            "Acc": f"{accuracy*100:.2f}%"
        })

    epoch_loss = running_loss / len(train_loader)

    epoch_accuracy = (running_accuracy / len(train_loader)) * 100

    return epoch_loss, epoch_accuracy


# =====================================================
# Validate One Epoch
# =====================================================

def validate_one_epoch():

    model.eval()

    running_loss = 0.0
    running_accuracy = 0.0

    progress_bar = tqdm(
        val_loader,
        desc="Validation",
        leave=False
    )

    with torch.no_grad():

        for images, labels in progress_bar:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            accuracy = calculate_accuracy(outputs, labels)

            running_loss += loss.item()

            running_accuracy += accuracy

            progress_bar.set_postfix({
                "Loss": f"{loss.item():.4f}",
                "Acc": f"{accuracy*100:.2f}%"
            })

    epoch_loss = running_loss / len(val_loader)

    epoch_accuracy = (running_accuracy / len(val_loader)) * 100

    return epoch_loss, epoch_accuracy
# =====================================================
# Main Training Loop
# =====================================================

if __name__ == "__main__":

    print(f"Using device: {device}")
    print("Starting training...")

    for epoch in range(NUM_EPOCHS):

        start_time = time.time()

        train_loss, train_acc = train_one_epoch()

        val_loss, val_acc = validate_one_epoch()

        scheduler.step(val_acc)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"\nEpoch [{epoch+1}/{NUM_EPOCHS}]"
        )

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}%"
        )

        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}%"
        )

        print(
            f"Time: {(time.time()-start_time):.2f}s"
        )

        # Save best model
        if val_acc > best_accuracy:

            best_accuracy = val_acc

            best_model_weights = copy.deepcopy(
                model.state_dict()
            )

            torch.save(
                best_model_weights,
                MODEL_SAVE_PATH
            )

            print("Best model saved!")

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

            print(
                f"No improvement "
                f"({epochs_without_improvement}/{EARLY_STOPPING_PATIENCE})"
            )

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

            print("Early stopping triggered.")

            break


    print("\nTraining completed.")
    print(
        f"Best Validation Accuracy: {best_accuracy:.2f}%"
    )