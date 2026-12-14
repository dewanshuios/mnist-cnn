import torch
import torch.nn.functional as F
from confusion_matrix import ConfusionMatrix

@torch.no_grad()
def evaluate_model(model, test_loader):
    model.eval()
    confusion_matrix = ConfusionMatrix()

    correct = 0
    total = 0

    for X, Y in test_loader:
        logits = model(X)
        predictions = logits.argmax(dim=1)

        confusion_matrix.update(Y, predictions)

        correct += (predictions == Y).sum().item()
        total += Y.size(0)

    confusion_matrix.found_most_frequent_missclassification()
    confusion_matrix.classification_report()

    return correct / total * 100

@torch.no_grad()
def calculate_validation_loss(model, val_loader):
    model.eval()

    total_loss = 0
    total_samples = 0

    for X, Y in val_loader:
        logits = model(X)
        loss = F.cross_entropy(
            logits, Y, reduction="sum"
        )

        total_loss += loss.item()
        total_samples += Y.size(0)

    return total_loss / total_samples
