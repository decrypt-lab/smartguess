"""
training/export_onnx.py
Exporta el checkpoint PyTorch del LSTM al formato ONNX para inferencia en Rust.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .lstm_model import PasswordLSTM


def export_to_onnx(checkpoint_path: str, output_path: str) -> None:
    """
    Carga el checkpoint .pt, exporta a ONNX y verifica con onnxruntime.

    Args:
        checkpoint_path: Ruta al archivo .pt (ej: models/checkpoints/lstm_best.pt)
        output_path:     Ruta de salida para el .onnx (ej: models/lstm_v1.onnx)
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"[export] Cargando checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu")

    model = PasswordLSTM()
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Input ficticio: batch=1, seq_len=10
    dummy_input = torch.zeros(1, 10, dtype=torch.long)

    print(f"[export] Exportando a ONNX (opset 17)…")
    torch.onnx.export(
        model,
        dummy_input,
        str(out),
        opset_version=17,
        export_params=True,
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "logits":    {0: "batch_size", 1: "seq_len"},
        },
        do_constant_folding=True,
    )
    print(f"[export] Modelo guardado: {out}")

    # Verificar con onnxruntime
    try:
        import onnxruntime as ort
        import numpy as np

        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        inp  = np.zeros((1, 10), dtype=np.int64)
        out_tensors = sess.run(None, {"input_ids": inp})

        print(f"[export] Verificación OK")
        print(f"         Input  shape: {sess.get_inputs()[0].shape}")
        print(f"         Output shape: {out_tensors[0].shape}")
    except ImportError:
        print("[export] onnxruntime no instalado, saltando verificación.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporta LSTM a ONNX")
    parser.add_argument("--checkpoint", default="models/checkpoints/lstm_best.pt")
    parser.add_argument("--output",     default="models/lstm_v1.onnx")
    args = parser.parse_args()

    export_to_onnx(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
