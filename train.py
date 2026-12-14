import torch
import torch.nn.functional as F

from dataset import create_dataloaders
from model import create_model
from evaluate import calculate_validation_loss, evaluate_model
from checkpoint import save
from visualize import plot_training_accuracy

batch_size = 32
epochs = 5
learning_rate = 0.01

# ---------------------------------------------------------
# Training Single EPOCH
# ---------------------------------------------------------

def train_one_epoch(model, train_loader, optimizer):
    total_loss = 0
    correct_predictions = 0
    total_images = 0

    for X, Y in train_loader:
         # 1. Clear previous gradients
        optimizer.zero_grad()

         # Forward propagation through all layers
        logits = model(X)

        # 3. Calculate loss
        loss = F.cross_entropy(logits, Y)

        # 4. Backpropagation
        loss.backward()

        # 5. Update weights
        optimizer.step()

        # Weight the batch mean by its image count before averaging over the epoch.
        total_loss += loss.item() * X.size(0)

        # Track accuracy
        predictions = torch.argmax(logits, dim=1)
        correct_predictions += (
            predictions == Y
        ).sum().item()
        total_images += Y.size(0)

    average_loss = total_loss / total_images
    accuracy = correct_predictions / total_images * 100

    return average_loss, accuracy

# ---------------------------------------------------------
# Training Model
# ---------------------------------------------------------

def train_model(model, train_loader, optimizer, validation_loader):
    training_losses = []
    training_accuracies = []

    for epoch in range(epochs):
        model.train()
        loss, accuracy = train_one_epoch(model, train_loader, optimizer)
        validation_loss = calculate_validation_loss(model, validation_loader)
        training_losses.append(loss)
        training_accuracies.append(accuracy)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {loss:.4f} | "
            f"Train Accuracy: {accuracy:.2f}% | "
            f"Validation Loss: {validation_loss:.4f}"
        )

    return training_losses, training_accuracies

def main():
    train_loader, validation_loader, test_loader = create_dataloaders(batchsize=batch_size)
    model = create_model()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate
    )

    _, training_accuracies = train_model(
        model,
        train_loader,
        optimizer,
        validation_loader
    )

    save(model)

    plot_training_accuracy(training_accuracies)

    test_accuracy = evaluate_model(
        model,
        test_loader
    )

    print(f"Test Accuracy: {test_accuracy:.2f}%")

if __name__ == "__main__":
    main()
