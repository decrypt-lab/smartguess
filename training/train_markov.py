"""
training/train_markov.py
Entrena una cadena de Markov de orden N sobre el dataset preprocesado.
Genera models/markov_order{N}.bin (serializado con msgpack para Rust/bincode).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


BOS = "\x02"   # begin-of-sequence
EOS = "\x03"   # end-of-sequence


def train_markov(wordlist_path: str, order: int = 3) -> dict[str, dict[str, float]]:
    """
    Entrena una cadena de Markov de orden N sobre el wordlist.

    Args:
        wordlist_path: Ruta al archivo de texto (una contraseña por línea)
        order:         Orden de la cadena (ventana de contexto)

    Returns:
        Tabla de transición: {contexto: {siguiente_char: log_prob}}
    """
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    with open(wordlist_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            password = line.strip()
            if not password:
                continue
            padded = BOS * order + password + EOS
            for i in range(order, len(padded)):
                context  = padded[i - order : i]
                next_chr = padded[i]
                counts[context][next_chr] += 1

    # Normalizar a log-probabilidades (Laplace smoothing +1 para evitar log(0))
    table: dict[str, dict[str, float]] = {}
    for context, nexts in counts.items():
        total = sum(nexts.values()) + len(nexts)    # Laplace +1
        table[context] = {
            c: math.log((count + 1) / total)
            for c, count in nexts.items()
        }

    return table


def save_json(table: dict, output_path: str) -> None:
    """Guarda la tabla como JSON (para inspección y conversión a bincode)."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    # Convertir char-keys a repr para JSON limpio
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(table, f, ensure_ascii=False, indent=2)
    print(f"[markov] Tabla guardada: {output_path}  ({len(table):,} contextos)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena cadena de Markov")
    parser.add_argument("--input",  default="data/processed/train.txt")
    parser.add_argument("--order",  type=int, default=3)
    parser.add_argument("--output", default="models/markov_order{order}.json")
    args = parser.parse_args()

    output = args.output.format(order=args.order)

    print(f"[markov] Entrenando orden={args.order} sobre {args.input}…")
    table = train_markov(args.input, args.order)

    save_json(table, output)
    print(f"[markov] Listo. Ejecuta el step de conversión a .bin desde el CLI de Rust.")


if __name__ == "__main__":
    main()
