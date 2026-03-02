"""
training/train_lstm.py
Loop de entrenamiento del LSTM con checkpoints y early stopping.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .lstm_model import PasswordLSTM

# ───────────────────────────── Hiperparámetros ──────────────────────────────

CONFIG = {
    "batch_size":   256,
    "seq_len":       20,        # longitud máxima de secuencia (padding / truncado)
    "embed_dim":    128,
    "hidden_dim":   256,
    "num_layers":     2,
    "dropout":      0.3,
    "lr":           3e-4,       # Adam con cosine annealing
    "epochs":        20,
    "clip_grad":    1.0,        # gradient clipping
    "patience":       3,        # early stopping si val_perplexity no mejora
    "device":       "cuda" if torch.cuda.is_available() else "cpu",
}

# ─────────────────────────────── Dataset ────────────────────────────────────

class PasswordDataset(Dataset):
    """Carga contraseñas y las convierte en secuencias de entrenamiento."""

    def __init__(self, path: str, seq_len: int = 20) -> None:
        self.seq_len = seq_len
        self.samples: list[list[int]] = []

        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                encoded = PasswordLSTM.encode(line.strip())
                if len(encoded) >= 2:
                    self.samples.append(encoded)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq   = self.samples[idx][: self.seq_len + 1]
        # Padding a seq_len+1 con EOS
        pad_len = self.seq_len + 1 - len(seq)
        seq += [PasswordLSTM.PAD_ID] * pad_len
        x = torch.tensor(seq[:-1], dtype=torch.long)   # input
        y = torch.tensor(seq[1:],  dtype=torch.long)   # target (shifted by 1)
        return x, y


# ───────────────────────────── Entrenamiento ────────────────────────────────

def compute_perplexity(loss: float) -> float:
    return math.exp(loss)


def run_epoch(
    model:     PasswordLSTM,
    loader:    DataLoader,
    criterion: nn.CrossEntropyLoss,
    optimizer: Adam | None,
    device:    str,
    clip_grad: float,
) -> float:
    """Una época de entrenamiento o validación. Retorna loss promedio."""
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_tokens = 0

    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, leave=False, desc="train" if training else "val"):
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)                        # (B, T, V)
            B, T, V = logits.shape
            loss = criterion(logits.reshape(B * T, V), y.reshape(B * T))

            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                optimizer.step()

            non_pad = (y != PasswordLSTM.PAD_ID).sum().item()
            total_loss   += loss.item() * non_pad
            total_tokens += non_pad

    return total_loss / max(total_tokens, 1)


def train(
    train_path: str,
    val_path:   str,
    output_dir: str,
    cfg:        dict = CONFIG,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = cfg["device"]

    print(f"[train] Dispositivo: {device}")
    print(f"[train] Cargando dataset…")

    train_ds = PasswordDataset(train_path, cfg["seq_len"])
    val_ds   = PasswordDataset(val_path,   cfg["seq_len"])

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg["batch_size"], shuffle=False, num_workers=2, pin_memory=True)

    model = PasswordLSTM(
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=PasswordLSTM.PAD_ID)
    optimizer = Adam(model.parameters(), lr=cfg["lr"])
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    best_val_ppl  = float("inf")
    patience_left = cfg["patience"]

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()

        train_loss = run_epoch(model, train_loader, criterion, optimizer, device, cfg["clip_grad"])
        val_loss   = run_epoch(model, val_loader,   criterion, None,      device, cfg["clip_grad"])
        scheduler.step()

        train_ppl = compute_perplexity(train_loss)
        val_ppl   = compute_perplexity(val_loss)
        elapsed   = time.time() - t0

        print(
            f"Epoch {epoch:02d}/{cfg['epochs']:02d} | "
            f"train_loss={train_loss:.4f} ppl={train_ppl:.2f} | "
            f"val_loss={val_loss:.4f} ppl={val_ppl:.2f} | "
            f"{elapsed:.1f}s"
        )

        # Guardar checkpoint
        ckpt_path = out / f"lstm_epoch{epoch:02d}.pt"
        torch.save({"epoch": epoch, "model_state": model.state_dict(), "val_ppl": val_ppl}, ckpt_path)

        # Early stopping
        if val_ppl < best_val_ppl:
            best_val_ppl  = val_ppl
            patience_left = cfg["patience"]
            best_path = out / "lstm_best.pt"
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "val_ppl": val_ppl}, best_path)
            print(f"  ✓ Mejor modelo guardado ({best_path})  ppl={val_ppl:.4f}")
        else:
            patience_left -= 1
            print(f"  No mejora. Patience restante: {patience_left}")
            if patience_left <= 0:
                print("[train] Early stopping activado.")
                break

    print(f"[train] Entrenamiento completado. Mejor val_ppl={best_val_ppl:.4f}")


# ──────────────────────────────── CLI ───────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena el modelo LSTM")
    parser.add_argument("--train",  default="data/processed/train.txt")
    parser.add_argument("--val",    default="data/processed/val.txt")
    parser.add_argument("--output", default="models/checkpoints")
    args = parser.parse_args()

    train(args.train, args.val, args.output)


if __name__ == "__main__":
    main()
