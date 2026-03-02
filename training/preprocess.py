"""
training/preprocess.py
Limpieza y filtrado masivo del dataset de contraseñas usando Polars.
Genera los splits train/val/test en data/processed/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl


def preprocess(input_path: str, output_dir: str) -> None:
    """
    Lee el dataset crudo y genera tres archivos:
        {output_dir}/train.txt  — 80%
        {output_dir}/val.txt    — 10%
        {output_dir}/test.txt   — 10%

    Filtros aplicados:
        • Longitud entre 4 y 20 caracteres
        • Solo caracteres ASCII imprimibles (0x20–0x7E)
        • Eliminación de duplicados
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[preprocess] Leyendo: {input_path}")

    df = pl.scan_csv(
        input_path,
        has_header=False,
        separator="\n",
        new_columns=["password"],
        infer_schema_length=0,          # todo como String
        ignore_errors=True,
    )

    df = (
        df
        # Longitud válida
        .filter(pl.col("password").str.len_chars().is_between(4, 20))
        # Solo ASCII imprimible
        .filter(pl.col("password").str.contains(r"^[\x20-\x7E]+$"))
        # Eliminar duplicados
        .unique(subset=["password"])
        .collect()
        # Barajar antes del split
        .sample(fraction=1.0, shuffle=True, seed=42)
    )

    n = len(df)
    print(f"[preprocess] Contraseñas válidas tras filtrado: {n:,}")

    split_train = int(n * 0.8)
    split_val   = int(n * 0.9)

    df[:split_train].write_csv(out / "train.txt", include_header=False)
    df[split_train:split_val].write_csv(out / "val.txt",   include_header=False)
    df[split_val:].write_csv(out / "test.txt",  include_header=False)

    print(f"[preprocess] train={split_train:,}  val={split_val - split_train:,}  test={n - split_val:,}")
    print(f"[preprocess] Archivos guardados en {out}/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocesa dataset de contraseñas")
    parser.add_argument("--input",  required=True, help="Ruta al archivo de entrada (ej: rockyou.txt)")
    parser.add_argument("--output", default="data/processed", help="Directorio de salida")
    args = parser.parse_args()

    preprocess(args.input, args.output)


if __name__ == "__main__":
    main()
