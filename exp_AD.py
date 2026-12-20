from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchinfo import summary

from data_factory.data_loader import Windows
from models.KANomaly import KANomaly
from utils.utils import set_seed


@dataclass(frozen=True)
class Settings:
    g: int
    n: int
    norm: str
    batch_size: int
    d_model: int
    embedding_dropout: float
    win_size: int
    patch_sizes: list[int]
    drop: float

    def __post_init__(self):
        if min(self.g, self.n, self.batch_size, self.d_model, self.win_size, *self.patch_sizes) < 1:
            raise ValueError("Model dimensions, patch sizes and batch size must be positive.")
        if not 0 <= self.embedding_dropout < 1 or not 0 <= self.drop < 1:
            raise ValueError("Embedding dropout and DropPath must be in [0, 1).")
        if self.norm not in ("BN", "IN", "LN"):
            raise ValueError("Use BN, IN or LN for normalization.")

    def model(self, channels):
        return KANomaly(
            win_size=self.win_size, num_chn=channels, patch_sizes=self.patch_sizes,
            gridsize=self.g, num_layers=self.n, norm=self.norm, drop=self.drop,
            d_model=self.d_model, embedding_dropout=self.embedding_dropout,
        )


def add_model_arguments(parser):
    parser.add_argument("--gridsize", type=int, required=True)
    parser.add_argument("--num_layers", type=int, required=True)
    parser.add_argument("--norm", choices=("BN", "IN", "LN"), required=True)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--d_model", type=int, required=True)
    parser.add_argument("--embedding_dropout", type=float, required=True)
    parser.add_argument("--win_size", type=int, required=True)
    parser.add_argument("--patch_sizes", type=int, nargs="+", required=True)
    parser.add_argument("--drop", type=float, required=True, help="DropPath probability")
    parser.add_argument("--num_epochs", type=int, required=True)


class Exp_AD:
    def __init__(self, config, channels, seed, device, *, tsb=False):
        self.config = config
        self.seed = seed
        self.device = device
        self.amp = device.type == "cuda"
        self.tsb = tsb
        self.stride = 1 if tsb else config.win_size
        set_seed(seed)
        self.model = config.model(channels).to(device)

    def loader(self, values, shuffle=False):
        generator = None
        if shuffle and self.tsb:
            generator = torch.Generator().manual_seed(self.seed)
        return DataLoader(
            Windows(values, self.model.win_size, self.stride),
            batch_size=self.config.batch_size, shuffle=shuffle,
            num_workers=0, pin_memory=self.amp, generator=generator,
        )

    @torch.no_grad()
    def validation_loss(self, loader):
        self.model.eval()
        losses = []
        with torch.cuda.amp.autocast(enabled=self.amp and not self.tsb):
            for batch in loader:
                x = batch.to(self.device, non_blocking=True)
                loss = F.mse_loss(self.model(x), x)
                losses.append(loss.item())
        if not np.isfinite(losses).all():
            raise FloatingPointError("Non-finite validation loss.")
        if self.tsb:
            return sum(losses) / len(losses)
        return float(np.average(losses))

    def train(self, data, epochs):
        torch.set_float32_matmul_precision("highest" if self.tsb else "medium")
        train = self.loader(data.train, shuffle=True)
        validation = self.loader(data.validation)
        lr = 1e-4
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        if not self.tsb:
            first_shape = next(iter(train)).shape
            summary(self.model, first_shape, device=self.device, verbose=0)

        scaler = torch.cuda.amp.GradScaler(enabled=self.amp)
        best_loss = float("inf")
        best_epoch = 0
        best_state = None
        for epoch in range(1, epochs + 1):
            self.model.train()
            for batch in train:
                optimizer.zero_grad(set_to_none=True)
                x = batch.to(self.device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=self.amp):
                    loss = F.mse_loss(self.model(x), x)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss in epoch {epoch}.")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            val = self.validation_loss(validation)
            if not self.tsb:
                print(f"Epoch {epoch}/{epochs}  validation MSE {val:.8f}", flush=True)
            if val < best_loss or (not self.tsb and val == best_loss):
                best_loss = val
                best_epoch = epoch
                best_state = {
                    k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                }
            elif epoch - best_epoch >= 3:
                break
            decay_step = epoch if self.tsb else epoch - 1
            for group in optimizer.param_groups:
                group["lr"] = lr * 0.98 ** decay_step

        if best_state is None or not all(torch.isfinite(v).all() for v in best_state.values()):
            raise FloatingPointError("Missing or non-finite best checkpoint.")
        self.model.zero_grad(set_to_none=True)
        self.model.load_state_dict(best_state)
        return {"best_epoch": best_epoch, "validation_loss": best_loss, "epochs_run": epoch}

    @torch.inference_mode()
    def score(self, values):
        self.model.eval()
        torch.set_float32_matmul_precision("highest")
        chunks = []
        for batch in self.loader(values):
            x = batch.to(self.device, non_blocking=True)
            error = F.mse_loss(self.model(x), x, reduction="none")
            score = error.mean(dim=(1, 2)) if self.tsb else error.mean(dim=-1)
            chunks.append(score.cpu().numpy())
        scores = np.concatenate(chunks).reshape(-1)
        if self.tsb:
            window = self.model.win_size
            scores = np.pad(scores, (window // 2, (window - 1) // 2), mode="edge")
        return scores
