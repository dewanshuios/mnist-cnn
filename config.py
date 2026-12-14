# Using pathlib.Path is useful because it works across operating systems
from pathlib import Path

# `__file__` represents path of the current Python file
BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT_DIR = BASE_DIR / "checkpoints"
MODEL_PATH = CHECKPOINT_DIR / "mnist_cnn.pth"