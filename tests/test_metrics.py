import io
import math
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import torch

from confusion_matrix import ConfusionMatrix
from evaluate import calculate_validation_loss, evaluate_model


class ConfusionMatrixTests(unittest.TestCase):
    def setUp(self):
        self.matrix = ConfusionMatrix(classes=3)
        self.matrix.update(torch.tensor([0, 0, 1]), torch.tensor([0, 1, 1]))
        self.matrix.update(torch.tensor([0, 2]), torch.tensor([1, 1]))

    def test_counts_accumulate_in_actual_label_rows(self):
        self.assertEqual(self.matrix.matrix.tolist(), [[1, 2, 0], [0, 1, 0], [0, 1, 0]])

    def test_reports_most_frequent_mistake(self):
        output = io.StringIO()
        with redirect_stdout(output):
            self.matrix.found_most_frequent_missclassification()

        self.assertEqual(
            output.getvalue().splitlines(),
            ["Actual: 0", "Predicted: 1", "Missclassified count: 2"],
        )

    def test_reports_per_class_metrics_including_zero_predictions(self):
        output = io.StringIO()
        with redirect_stdout(output):
            self.matrix.classification_report()

        rows = [line.split() for line in output.getvalue().splitlines()[1:]]
        self.assertEqual(rows, [
            ["0", "1.00", "0.33", "0.50", "3"],
            ["1", "0.25", "1.00", "0.40", "1"],
            ["2", "0.00", "0.00", "0.00", "1"],
        ])


class EvaluationTests(unittest.TestCase):
    def test_test_accuracy_counts_each_image_across_batches(self):
        batches = [
            (torch.tensor([[2.0, 0.0], [0.0, 2.0]]), torch.tensor([0, 1])),
            (torch.tensor([[2.0, 0.0]]), torch.tensor([1])),
        ]

        with patch("evaluate.plot_wrong_predictions"), patch("evaluate.plot_confusion_matrix"), redirect_stdout(io.StringIO()):
            accuracy = evaluate_model(torch.nn.Identity(), batches)

        self.assertAlmostEqual(accuracy, 200 / 3)

    def test_validation_loss_averages_over_images(self):
        batches = [
            (torch.tensor([[0.0, 0.0], [0.0, 0.0]]), torch.tensor([0, 1])),
            (torch.tensor([[0.0, math.log(3)]]), torch.tensor([0])),
        ]

        loss = calculate_validation_loss(torch.nn.Identity(), batches)

        expected = (2 * math.log(2) + math.log(4)) / 3
        self.assertAlmostEqual(loss, expected, places=6)
