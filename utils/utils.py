import json
import os
import random
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (2025, 2026, 2027)


def setup_device(name):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Select --device cpu for a CPU run.")
        if device.index is not None:
            torch.cuda.set_device(device)
    elif device.type != "cpu":
        raise ValueError("Select cpu, cuda, or cuda:N.")
    return device


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def print_summary(rows, metrics, scale=1, digits=4):
    for key in metrics:
        values = scale * np.array([row[key] for row in rows])
        message = f"{key:10} {values.mean():.{digits}f}"
        if len(values) > 1:
            message += f" ± {values.std(ddof=1):.{digits}f}"
        print(message)
