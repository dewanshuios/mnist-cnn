import torch
import torch.nn.functional as F

from confusion_matrix import ConfusionMatrix
from visualize import plot_confusion_matrix, plot_wrong_predictions

@torch.no_grad()
def evaluate_model(model, test_loader):
    model.eval()
    confusion_matrix = ConfusionMatrix()

    correct = 0
    total = 0

    wrong_images = []
    wrong_output = []
    wrong_predictions = []
    wrong_confidences = []

    for X, Y in test_loader:
        logits = model(X)

        # Softmax gives the confidence scores displayed with misclassified images.
        probabilities = F.softmax(logits, dim=1)
        confidences, predictions = torch.max(probabilities, dim=1)

        confusion_matrix.update(Y, predictions)

        correct += (predictions == Y).sum().item()
        total += Y.size(0)

        wrong_mask = predictions != Y

        # Keep misclassified examples on the CPU for visualization.
        wrong_images.extend(X[wrong_mask].cpu())
        wrong_output.extend(Y[wrong_mask].cpu().tolist())
        wrong_predictions.extend(
            predictions[wrong_mask].cpu().tolist()
        )
        wrong_confidences.extend(
            confidences[wrong_mask].cpu().tolist()
        )

    plot_wrong_predictions(
        wrong_images,
        wrong_output,
        wrong_predictions,
        wrong_confidences
    )
    confusion_matrix.found_most_frequent_missclassification()
    confusion_matrix.classification_report()
    plot_confusion_matrix(confusion_matrix.matrix)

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
