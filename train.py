import torch

from dataset import create_dataloaders
from model import create_model

def main():
    train_loader, validation_loader, test_loader = create_dataloaders()
    model = create_model()

if __name__ == "__main__":
    main()