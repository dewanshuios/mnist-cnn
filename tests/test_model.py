import unittest

import torch

from model import create_model


class ModelTests(unittest.TestCase):
    def test_returns_ten_logits_per_image(self):
        model = create_model().eval()

        with torch.no_grad():
            for batch_size in (1, 4):
                with self.subTest(batch_size=batch_size):
                    images = torch.zeros(batch_size, 1, 28, 28)
                    logits = model(images)
                    self.assertEqual(logits.shape, (batch_size, 10))
                    self.assertTrue(torch.isfinite(logits).all().item())
