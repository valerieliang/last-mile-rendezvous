"""Device selection, seeding, checkpoint helpers."""
import random

import numpy as np
import torch


def get_device(name="auto"):
    """Return a torch.device. 'cuda' fails loudly when CUDA is unavailable."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
        if name == "cpu":
            print("[warn] CUDA not available, falling back to CPU.")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "--device cuda was requested but torch.cuda.is_available() is "
            "False. Install a CUDA build of PyTorch (see README) or use "
            "--device cpu.")
    dev = torch.device(name)
    if dev.type == "cuda":
        print(f"[info] Using GPU: {torch.cuda.get_device_name(dev)}")
    else:
        print("[info] Using CPU")
    return dev


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(path, model, meta=None):
    torch.save({"state_dict": model.state_dict(), "meta": meta or {}}, path)


def load_checkpoint(path, model, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    return ckpt.get("meta", {})
