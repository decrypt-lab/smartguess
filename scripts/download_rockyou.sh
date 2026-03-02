#!/usr/bin/env bash
# scripts/download_rockyou.sh
# Descarga y verifica rockyou.txt desde una fuente pública.
# Ejecutar desde la raíz del proyecto SmartGuess.

set -euo pipefail

OUTPUT="data/raw/rockyou.txt"
URL="https://github.com/brannondorsey/naive-hashcat/releases/download/data/rockyou.txt"
SHA256_EXPECTED="9076652d8ae75c0288b7de5e524f3cfd4afa252d4d1a91d729b1584f16cc0a48"

mkdir -p data/raw

if [[ -f "$OUTPUT" ]]; then
    echo "[download] $OUTPUT ya existe, verificando integridad…"
else
    echo "[download] Descargando rockyou.txt (~134MB)…"
    curl -L -o "$OUTPUT" "$URL" --progress-bar

    if [[ $? -ne 0 ]]; then
        echo "[download] ERROR: Fallo al descargar. Descarga manual:"
        echo "           wget -O $OUTPUT $URL"
        exit 1
    fi
fi

# Verificar SHA256
if command -v sha256sum &>/dev/null; then
    CHECKSUM=$(sha256sum "$OUTPUT" | awk '{print $1}')
    if [[ "$CHECKSUM" == "$SHA256_EXPECTED" ]]; then
        echo "[download] ✓ Checksum OK"
    else
        echo "[download] ⚠  Checksum no coincide (puede ser una versión diferente)"
        echo "           Esperado: $SHA256_EXPECTED"
        echo "           Obtenido: $CHECKSUM"
    fi
else
    echo "[download] sha256sum no disponible, saltando verificación de integridad"
fi

LINES=$(wc -l < "$OUTPUT")
echo "[download] Archivo: $OUTPUT  ($LINES líneas, $(du -sh "$OUTPUT" | cut -f1))"
echo "[download] Listo para preprocesamiento: python -m training.preprocess --input $OUTPUT"
