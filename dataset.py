import torch

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

def create_dataloaders(batchsize=32):
    transform = transforms.ToTensor()

    full_train_data = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    test_data = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    train_data, validation_data = random_split(
        full_train_data,
        [50000, 10000],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_data,
        batch_size=batchsize,
        shuffle=True
    )

    validation_loader = DataLoader(
        validation_data,
        batch_size=batchsize,
        shuffle=False
    )

    test_loader = DataLoader(
        test_data,
        batch_size=batchsize,
        shuffle=False
    )

    return train_loader, validation_loader, test_loader
