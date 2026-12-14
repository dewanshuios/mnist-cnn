import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import checkpoint
from model import create_model


class CheckpointTests(unittest.TestCase):
    def test_save_and_load_restore_weights_and_logits(self):
        original = create_model().eval()
        restored = create_model().eval()
        images = torch.ones(2, 1, 28, 28)

        with torch.no_grad():
            for parameter in restored.parameters():
                parameter.zero_()
            expected_logits = original(images)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoints" / "mnist_cnn.pth"
            with patch.object(checkpoint, "MODEL_PATH", path):
                checkpoint.save(original)
                self.assertTrue(path.is_file())
                checkpoint.load(restored)

        for name, value in original.state_dict().items():
            with self.subTest(parameter=name):
                torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)

        with torch.no_grad():
            torch.testing.assert_close(restored(images), expected_logits)
