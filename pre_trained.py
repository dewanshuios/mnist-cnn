from model import create_model
from checkpoint import load
from dataset import create_dataloaders
from evaluate import evaluate_model


def main():
    model = create_model()
    load(model)

    _, _, test_loader = create_dataloaders()
    accuracy = evaluate_model(model, test_loader)

    print(f"Test Accuracy: {accuracy:.2f}%")

if __name__ == "__main__":
    main()