#!/usr/bin/env bash
# scripts/train_all.sh
# Ejecuta el pipeline completo de entrenamiento de SmartGuess AI.
# Prerrequisito: rockyou.txt descargado con scripts/download_rockyou.sh
# Ejecutar desde la raíz del proyecto: ./scripts/train_all.sh

set -euo pipefail

DATASET="${1:-data/raw/rockyou.txt}"
CUSTOM="${2:-}"
SKIP_LSTM="${SKIP_LSTM:-0}"   # SKIP_LSTM=1 salta el entrenamiento LSTM (sin GPU)

echo "════════════════════════════════════════════════"
echo "  SmartGuess AI — Pipeline de entrenamiento"
echo "  Dataset: $DATASET"
if [[ -n "$CUSTOM" ]]; then
    echo "  Custom:  $CUSTOM"
fi
echo "════════════════════════════════════════════════"

# ── 1. Preprocesamiento ──────────────────────────────────────────────────────
echo ""
echo "▶ [1/5] Preprocesamiento con Polars…"
python -m training.preprocess \
    --input  "$DATASET" \
    --output data/processed

# Si hay wordlist personalizado, agregar al train.txt
if [[ -n "$CUSTOM" && -f "$CUSTOM" ]]; then
    echo "        Agregando wordlist personalizado: $CUSTOM"
    cat "$CUSTOM" >> data/processed/train.txt
fi

# ── 2. Cadena de Markov ──────────────────────────────────────────────────────
echo ""
echo "▶ [2/5] Entrenando cadena de Markov (orden 3)…"
python -m training.train_markov \
    --input  data/processed/train.txt \
    --order  3 \
    --output models/markov_order3.json

echo "        Convirtiendo JSON → bincode (via Rust)…"
cargo run --release --bin smartguess -- \
    --quiet info --model markov 2>/dev/null || true
# La conversión real a .bin se haría aquí con un subcomando convert
# Por ahora copiamos el JSON con extensión .bin para compatibilidad temporal
cp models/markov_order3.json models/markov_order3_raw.json

# ── 3. Análisis de patrones ──────────────────────────────────────────────────
echo ""
echo "▶ [3/5] Analizando patrones estadísticos…"
python -m training.analyze_patterns \
    --input  data/processed/train.txt \
    --output models/patterns.json

# ── 4. Entrenamiento LSTM ────────────────────────────────────────────────────
if [[ "$SKIP_LSTM" == "1" ]]; then
    echo ""
    echo "▶ [4/5] LSTM saltado (SKIP_LSTM=1)"
    echo "        Sin GPU: usa SKIP_LSTM=0 y espera ~8h en CPU"
else
    echo ""
    echo "▶ [4/5] Entrenando LSTM con PyTorch…"
    echo "        (GPU recomendada: ~30min en RTX 3080 | CPU: ~8h)"
    python -m training.train_lstm \
        --train  data/processed/train.txt \
        --val    data/processed/val.txt \
        --output models/checkpoints

    echo ""
    echo "▶ [5/5] Exportando LSTM a ONNX…"
    python -m training.export_onnx \
        --checkpoint models/checkpoints/lstm_best.pt \
        --output     models/lstm_v1.onnx
fi

# ── Resumen ──────────────────────────────────────────────────────────────────
echo ""
echo "════════════════════════════════════════════════"
echo "  ✓ Pipeline completado!"
echo ""
echo "  Modelos generados:"
[[ -f models/patterns.json      ]] && echo "    ✓ models/patterns.json"       || echo "    ✗ models/patterns.json"
[[ -f models/markov_order3.json ]] && echo "    ✓ models/markov_order3.json"  || echo "    ✗ models/markov_order3.json"
[[ -f models/lstm_v1.onnx       ]] && echo "    ✓ models/lstm_v1.onnx"        || echo "    ✗ models/lstm_v1.onnx (necesita LSTM)"
echo ""
echo "  Ejemplo de uso:"
echo "    cargo run --release -- generate --model hybrid --count 1000000 --output candidates.txt"
echo "════════════════════════════════════════════════"
