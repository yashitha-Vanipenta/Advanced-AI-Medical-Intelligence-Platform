import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


class Config:
    IMAGE_SIZE = 224
    BATCH_SIZE = 32
    NUM_WORKERS = 2

    TRAIN_DIR = "dataset/train"
    VAL_DIR = "dataset/val"
    TEST_DIR = "dataset/test"


train_transform = transforms.Compose([
    transforms.Resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE)),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(5),

    transforms.RandomAffine(
        degrees=0,
        translate=(0.05, 0.05),
        scale=(0.95, 1.05)
    ),

    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


test_transform = transforms.Compose([
    transforms.Resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def get_datasets():

    train_dataset = datasets.ImageFolder(
        Config.TRAIN_DIR,
        transform=train_transform
    )

    val_dataset = datasets.ImageFolder(
        Config.VAL_DIR,
        transform=test_transform
    )

    test_dataset = datasets.ImageFolder(
        Config.TEST_DIR,
        transform=test_transform
    )

    return train_dataset, val_dataset, test_dataset


def get_dataloaders():

    train_dataset, val_dataset, test_dataset = get_datasets()

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=pin_memory
    )

    class_names = train_dataset.classes

    return train_loader, val_loader, test_loader, class_names


if __name__ == "__main__":

    train_loader, val_loader, test_loader, classes = get_dataloaders()

    print("Classes :", classes)
    print("Training Images :", len(train_loader.dataset))
    print("Validation Images :", len(val_loader.dataset))
    print("Testing Images :", len(test_loader.dataset))