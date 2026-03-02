#!/usr/bin/env bash
# scripts/benchmark.sh
# Mide el throughput de generación de candidatos para cada modelo.
# Ejecutar desde la raíz del proyecto: ./scripts/benchmark.sh

set -euo pipefail

COUNT="${1:-10000000}"   # 10M por defecto

echo "════════════════════════════════════════════════"
echo "  SmartGuess AI — Benchmark de throughput"
echo "  Candidatos por modelo: $COUNT"
echo "════════════════════════════════════════════════"
echo ""

BIN="./target/release/smartguess"

# Compilar en release si no existe
if [[ ! -f "$BIN" ]]; then
    echo "[bench] Compilando en modo release…"
    cargo build --release --quiet
fi

# ── Función de benchmark ─────────────────────────────────────────────────────
run_bench() {
    local model="$1"
    local label="$2"

    echo -n "▶ $label ($model)… "
    $BIN --quiet bench --model "$model" --count "$COUNT" 2>/dev/null || {
        echo "SALTADO (modelo no disponible)"
        return
    }
}

# ── Benchmarks ───────────────────────────────────────────────────────────────
run_bench "pattern" "Patrones estadísticos  (~50M/s esperado)"
run_bench "markov"  "Markov orden 3         (~5M/s esperado)"
run_bench "lstm"    "LSTM ONNX              (~200K/s esperado)"
run_bench "hybrid"  "Híbrido                (~3M/s esperado)"

echo ""
echo "════════════════════════════════════════════════"
echo "  Benchmark completado."
echo "════════════════════════════════════════════════"
