import torch

from config import MODEL_PATH

def save(model):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        model.state_dict(),
        MODEL_PATH
    )

def load(model):
    state = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )
    model.load_state_dict(state)