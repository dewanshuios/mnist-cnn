import torch

class ConfusionMatrix:
    def __init__(self, classes=10):
        self.classes = classes

        self.matrix = torch.zeros(
            (classes, classes),
            dtype=torch.int64
        )

    def update(self, labels, predictions):
        for actual, predicted in zip(labels, predictions):
            self.matrix[
                actual.item(),
                predicted.item()
            ] += 1

    def found_most_frequent_missclassification(self):
        wrong_counts = self.matrix.clone()
        wrong_counts.fill_diagonal_(0)

        index = wrong_counts.argmax().item()

        actual = index // self.classes
        predicted = index % self.classes

        count = wrong_counts[actual, predicted].item()

        if count == 0:
            print("No missclassification")
            return

        print(f"Actual: {actual}")
        print(f"Predicted: {predicted}")
        print(f"Missclassified count: {count}")

    def classification_report(self):
        print(
            f"{'Class' :<8}"
            f"{'Precision' :<12}"
            f"{'Recall' :<12}"
            f"{'F1-score' :<12}"
            f"{'Support' :<10}"
        )

        for digit in range(self.classes):
            TP = self.matrix[digit, digit].item()

            actual_count = self.matrix[digit, :].sum().item()
            predicted_count = self.matrix[:, digit].sum().item()

            FN = actual_count - TP
            FP = predicted_count - TP

            # if condition prevernts division byt 0, if the model never predicts a particular digit
            precision = TP / (TP + FP) if (TP + FP) > 0 else 0
            recall = TP / (TP + FN) if (TP + FN) > 0 else 0

            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall > 0
                else 0
            )

            print(
            f"{digit :<8}"
                f"{precision:<12.2f}"
                f"{recall:<12.2f}"
                f"{f1:<12.2f}"
                f"{actual_count:<10}"
        )
