# SmartGuess AI — Generador Inteligente de Contraseñas

Generador de candidatos de contraseñas basado en modelos estadísticos y ML.

## Stack

| Capa                     | Tecnología                  |
| ------------------------ | --------------------------- |
| Entrenamiento LSTM       | Python + PyTorch            |
| Preprocesamiento         | Python + Polars             |
| Cadenas de Markov        | Rust nativo                 |
| Inferencia en producción | Rust + `ort` (ONNX Runtime) |
| Generador de candidatos  | Rust                        |
| CLI                      | Rust + `clap`               |

## Inicio rápido

### 1. Entrenamiento (una sola vez)

```bash
# Descargar rockyou
./scripts/download_rockyou.sh

# Preprocesar + entrenar todos los modelos
./scripts/train_all.sh
```

### 2. Compilar la CLI en Rust

```bash
cargo build --release
```

### 3. Generar candidatos

```bash
# 1M candidatos con modelo híbrido
./target/release/smartguess generate --model hybrid --count 1000000 --output candidates.txt

# Con semilla (si se conoce el prefijo)
./target/release/smartguess generate --model lstm --seed "victor" --count 50000 --output victor_cands.txt
```

## Arquitectura

```
smartguess/
├── Cargo.toml                   # Workspace Rust
├── pyproject.toml               # Proyecto Python
├── models/                      # Modelos entrenados (excluidos de git)
│   ├── lstm_v1.onnx
│   ├── markov_order3.bin
│   └── patterns.json
├── data/
│   ├── raw/                     # Datasets sin procesar
│   └── processed/               # Splits train/val/test
├── training/                    # Pipeline Python (solo entrenamiento)
│   ├── preprocess.py
│   ├── lstm_model.py
│   ├── train_lstm.py
│   ├── export_onnx.py
│   ├── train_markov.py
│   ├── analyze_patterns.py
│   └── evaluate.py
├── crates/
│   ├── smartguess-cli/          # Binario principal
│   ├── generator/               # Motor de generación
│   └── shared/                  # Tipos compartidos
├── tests/
└── scripts/
```

## Comandos de la CLI

```
smartguess generate  --model <markov|lstm|pattern|hybrid>
                     --count <N>
                     --temperature <T>
                     --sampling <greedy|top-k|nucleus|temperature>
                     --top-k <K>
                     --min-len <N>  --max-len <N>
                     --seed <TEXT>
                     --output <FILE>
                     --no-dedup
                     --quiet

smartguess train     --dataset data/raw/rockyou.txt --custom data/raw/custom.txt
smartguess evaluate  --model lstm --test data/processed/test.txt
smartguess info      --model markov
smartguess bench     --model hybrid --count 10000000
```

## Integración con otros crackers

```bash
# Pipe directo con FastArchiveCrack
smartguess generate --model hybrid --count 5000000 --quiet \
  | fastarchivecrack crack secreto.zip --wordlist -

# Hashcat
smartguess generate --model lstm --count 10000000 --output cands.txt
hashcat -m 13600 hash.txt cands.txt
```

## Métricas objetivo

| Métrica                 | Objetivo            |
| ----------------------- | ------------------- |
| Perplexity (LSTM)       | < 5.0               |
| Hit rate @100K          | > 15%               |
| Throughput Markov       | > 5M candidatos/s   |
| Throughput LSTM         | > 200K candidatos/s |
| Diversidad (1M muestra) | > 95% únicos        |
