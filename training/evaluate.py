"""
training/evaluate.py
Métricas de calidad del modelo LSTM: perplexity, hit rate y diversidad.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .lstm_model import PasswordLSTM
from .train_lstm import PasswordDataset


# ──────────────────────────────── Perplexity ────────────────────────────────

def evaluate_perplexity(model: PasswordLSTM, test_path: str, batch_size: int = 256, device: str = "cpu") -> float:
    """
    Calcula la perplejidad del modelo sobre el conjunto de test.
    Perplejidad < 5.0 indica un modelo bien entrenado.
    """
    ds     = PasswordDataset(test_path, seq_len=20)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    criterion = nn.CrossEntropyLoss(ignore_index=PasswordLSTM.PAD_ID, reduction="sum")

    model.eval()
    total_loss   = 0.0
    total_tokens = 0

    with torch.no_grad():
        for x, y in tqdm(loader, desc="perplexity"):
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            B, T, V = logits.shape
            loss = criterion(logits.reshape(B * T, V), y.reshape(B * T))
            total_loss   += loss.item()
            total_tokens += (y != PasswordLSTM.PAD_ID).sum().item()

    avg_loss = total_loss / max(total_tokens, 1)
    return math.exp(avg_loss)


# ──────────────────────────────── Hit Rate ───────────────────────────────────

def evaluate_hit_rate(
    model:       PasswordLSTM,
    test_path:   str,
    k_values:    list[int],
    temperature: float = 1.0,
    device:      str = "cpu",
) -> dict[int, float]:
    """
    Genera k_max candidatos y mide qué % del test set aparece entre ellos.

    Args:
        k_values: Lista de thresholds, ej: [1_000, 10_000, 100_000]

    Returns:
        {1000: 1.5, 10000: 8.2, 100000: 18.7}  — porcentajes
    """
    from .lstm_model import PasswordLSTM as M

    # Cargar test set
    test_passwords: set[str] = set()
    with open(test_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            pw = line.strip()
            if pw:
                test_passwords.add(pw)

    k_max = max(k_values)
    hits  = {k: 0 for k in k_values}
    generated: set[str] = set()

    model.eval()
    print(f"[evaluate] Generando {k_max:,} candidatos (temperature={temperature})…")

    with torch.no_grad():
        while len(generated) < k_max:
            # Generación autoregresiva simple (greedy/temperature)
            tokens = [M.BOS_ID]
            result = []
            for _ in range(20):
                x = torch.tensor([tokens], dtype=torch.long, device=device)
                logits, _ = model(x)
                last_logits = logits[0, -1, :] / temperature
                probs = torch.softmax(last_logits, dim=-1)
                next_token = torch.multinomial(probs, 1).item()
                if next_token == M.EOS_ID:
                    break
                if next_token != M.BOS_ID:
                    result.append(next_token)
                tokens.append(next_token)

            candidate = M.decode(result)
            if candidate and candidate not in generated:
                generated.add(candidate)
                n = len(generated)
                for k in k_values:
                    if n <= k and candidate in test_passwords:
                        hits[k] += 1

    total = len(test_passwords)
    return {k: round(hits[k] / total * 100, 3) for k in k_values}


# ──────────────────────────────────── CLI ───────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa el modelo LSTM")
    parser.add_argument("--checkpoint", default="models/checkpoints/lstm_best.pt")
    parser.add_argument("--test",       default="data/processed/test.txt")
    parser.add_argument("--device",     default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hit-rate",   action="store_true", help="Calcular hit rate (lento)")
    args = parser.parse_args()

    print(f"[evaluate] Cargando modelo desde {args.checkpoint}…")
    ckpt = torch.load(args.checkpoint, map_location=args.device)
    model = PasswordLSTM()
    model.load_state_dict(ckpt["model_state"])
    model = model.to(args.device)

    ppl = evaluate_perplexity(model, args.test, device=args.device)
    print(f"\n{'═'*40}")
    print(f"  Perplejidad:  {ppl:.4f}  (objetivo < 5.0)")

    if args.hit_rate:
        hit_rates = evaluate_hit_rate(model, args.test, k_values=[1_000, 10_000, 100_000], device=args.device)
        for k, rate in sorted(hit_rates.items()):
            print(f"  Hit rate @{k:<7,}  {rate:.3f}%")

    print(f"{'═'*40}\n")


if __name__ == "__main__":
    main()
