import matplotlib.pyplot as plt
import random

def plot_training_accuracy(training_accuracies):
    epochs = len(training_accuracies)

    plt.figure(figsize=(8, 5))

    plt.plot(
        range(1, epochs + 1),
        training_accuracies,
        marker="o",
        label="Training accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("CNN Training Accuracy vs Epoch")
    plt.xticks(range(1, epochs + 1))
    plt.ylim(0, 100)
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()
    plt.close()

def plot_wrong_predictions(
    wrong_images,
    wrong_output,
    wrong_predictions,
    wrong_confidences
):
    num_images = min(16, len(wrong_images))

    if num_images == 0:
        print("No incorrect images to display.")
        return

    rng = random.Random(42)

    # rng.sample(range(10),3) # rng.sample(range(10),3) means
    indices = rng.sample(
        range(len(wrong_images)), num_images
    )

    # fig - entire canvas, axes - individual graph, ways to arrange graphs inside figure
    # 4, 4 means 4 rows and 4 columns
    fig, axes = plt.subplots(4, 4, figsize=(10, 11))

    for ax, index in zip(axes.flat, indices):
        # .squeeze removes 1 dimension i.e channels in case of wrong images
        image = wrong_images[index].squeeze()
        actual = wrong_output[index]
        predicted = wrong_predictions[index]
        confidence = wrong_confidences[index]

        ax.imshow(image, cmap="gray")
        ax.set_title(
            f"Actual: {actual} | Pred: {predicted}\n"
            f"Confidence: {confidence:.1%}"
        )

    for ax in axes.flat:
        # hides x and y axes
        ax.axis("off")

    # Fix spacing between graphs
    plt.tight_layout()
    plt.show()
    # Frees up memory, only needed when graphs are created in loop
    # otherwise plt.show automatically unregisters the figure
    plt.close(fig)


def plot_confusion_matrix(confusion_matrix):
    fig, axes = plt.subplots(figsize=(8, 6))
    image = axes.imshow(
        confusion_matrix.cpu().numpy(),
        cmap="Blues"
    )

    fig.colorbar(image, ax=axes)
    axes.set_xticks(range(10))
    axes.set_yticks(range(10))

    axes.set_xlabel("Predicted Digit")
    axes.set_ylabel("Actual Digit")
    axes.set_title("MNIST Confusion Matrix")

    # Adding digits inside each cell
    for i in range(10):
        for j in range(10):
            axes.text(
                j,i,
                int(confusion_matrix[i, j]),
                ha="center",
                va="center"
            )

    plt.show()
    plt.close(fig)
