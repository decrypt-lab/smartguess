# Plan de Proyecto: SmartGuess AI — Generador Inteligente de Contraseñas

## Stack Tecnológico y Justificación

Este proyecto usa **la tecnología correcta para cada capa**, no una sola para todo:

| Capa                          | Tecnología                  | Justificación                                                                                              |
| ----------------------------- | --------------------------- | ---------------------------------------------------------------------------------------------------------- |
| **Entrenamiento LSTM**        | Python + PyTorch            | El GIL no importa aquí: PyTorch lo libera durante operaciones tensorial. Ecosistema ML más maduro y activo |
| **Preprocesamiento de datos** | Python + Polars             | 10× más rápido que pandas para filtrar millones de contraseñas                                             |
| **Cadenas de Markov**         | Rust nativo                 | Pura aritmética probabilística: sin ML, sin overhead, máxima velocidad                                     |
| **Inferencia en producción**  | Rust + `ort` (ONNX Runtime) | Exportar el LSTM a ONNX y correrlo en Rust: misma precisión, ~5× más rápido que Python en inferencia       |
| **Generador de candidatos**   | Rust                        | Genera millones de candidatos/s con salida buffereada hacia crackers                                       |
| **CLI e integración**         | Rust + `clap`               | Un solo binario estático, integrable con los otros proyectos del workspace                                 |

> **Principio de diseño:** Python donde Python es insustituible (ecosistema de entrenamiento), Rust donde Rust es insuperable (inferencia de alta velocidad, generación masiva de candidatos). Esta es la arquitectura estándar en producción de empresas como Meta, Uber y Spotify para sus pipelines ML.

### ¿Por qué no Python puro para todo?

| Criterio                          | Python + TensorFlow/Keras         | Este stack (PyTorch + Rust ONNX) |
| --------------------------------- | --------------------------------- | -------------------------------- |
| Entrenamiento                     | ✅ Correcto                       | ✅ Mejor (PyTorch más flexible)  |
| Inferencia (1 contraseña)         | ~2–5ms (Python overhead)          | ~0.1–0.3ms (Rust + ONNX Runtime) |
| Generación masiva (1M candidatos) | ~30–120s (GIL, objetos Python)    | ~0.5–2s (Rust, stack allocation) |
| Binario distribuible              | ❌ Requiere Python + CUDA runtime | ✅ Un binario estático           |
| Integración con crackers          | Subprocess frágil                 | Pipe nativo entre procesos Rust  |
| Uso de memoria (inferencia)       | ~300–800MB (Python runtime)       | ~30–80MB (solo ONNX Runtime)     |

---

## Modelos Implementados

### Modelo 1: LSTM Generativo (carácter a carácter)

Aprende la distribución de caracteres en contraseñas reales y genera nuevas con la misma "forma":

```
Input:  "victo"  →  LSTM  →  softmax(charset)  →  muestra "r" con P=0.34
Input:  "victor" →  LSTM  →  softmax(charset)  →  muestra "2" con P=0.28
→ Genera: "victor2023", "victor1!", "victor_ok"
```

**Entrenado con:**

- `rockyou.txt` (14M contraseñas)
- Contraseñas predefinidas del usuario
- Listas públicas (SecLists, Weakpass)

### Modelo 2: Cadenas de Markov (orden N)

Modelo probabilístico más simple y más rápido que LSTM. Genera caracteres basándose en los N anteriores:

```
Orden 3, learned from rockyou:
P(siguiente | "pas") = { 's':0.41, 'w':0.32, 'i':0.18, ... }
P(siguiente | "ass") = { 'w':0.55, '1':0.22, 'o':0.12, ... }
→ Genera: "password1", "passw0rd", "password123"
```

**Ventaja sobre LSTM:** 100× más rápido en inferencia, sin GPU, implementado en Rust puro.

### Modelo 3: Reglas Estadísticas + Patrones

Analiza patrones estructurales en datasets de contraseñas reales:

```
Patrones más frecuentes en rockyou:
  [word][year]      → "victor2023"  (31.2%)
  [word][number]    → "victor123"   (24.8%)
  [word][symbol]    → "victor!"     (11.3%)
  [word][word]      → "victordancer"  (8.1%)
  [leet(word)]      → "v1ct0r"       (6.4%)
```

---

## Arquitectura del Proyecto

```
smartguess/
├── Cargo.toml                          # Workspace Rust
├── pyproject.toml                      # Proyecto Python (uv / pip)
├── README.md
├── models/                             # Modelos entrenados (excluidos de git)
│   ├── lstm_v1.onnx                    # LSTM exportado a ONNX
│   ├── markov_order3.bin               # Cadena de Markov serializada (bincode)
│   └── patterns.json                   # Distribución de patrones estadísticos
├── data/
│   ├── raw/                            # Datasets sin procesar
│   │   ├── rockyou.txt                 # Wordlist base
│   │   └── custom.txt                  # Contraseñas del usuario
│   └── processed/
│       ├── train.txt                   # 80% para entrenamiento
│       ├── val.txt                     # 10% validación
│       └── test.txt                    # 10% evaluación
├── training/                           # Pipeline Python (solo para entrenamiento)
│   ├── __init__.py
│   ├── preprocess.py                   # Limpieza y filtrado con Polars
│   ├── lstm_model.py                   # Definición del modelo PyTorch
│   ├── train_lstm.py                   # Loop de entrenamiento + checkpoints
│   ├── export_onnx.py                  # Exporta .pt → .onnx
│   ├── train_markov.py                 # Entrena cadena de Markov → .bin
│   ├── analyze_patterns.py             # Extrae patrones estadísticos → .json
│   └── evaluate.py                     # Métricas: perplexity, top-k accuracy
├── crates/
│   ├── smartguess-cli/                 # Binario principal
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── main.rs
│   │       └── cli.rs
│   ├── generator/                      # Motor de generación de candidatos
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── lstm_inference.rs       # Inferencia ONNX en Rust
│   │       ├── markov.rs               # Cadena de Markov en Rust puro
│   │       ├── pattern_expander.rs     # Expande patrones estadísticos
│   │       ├── sampler.rs              # Muestreo: greedy, top-k, temperature
│   │       ├── deduplicator.rs         # Bloom filter para evitar duplicados
│   │       └── output.rs              # Escribe candidatos a stdout / archivo
│   └── shared/                         # Tipos compartidos con otros crackers
│       ├── Cargo.toml
│       └── src/
│           └── lib.rs
├── tests/
│   ├── fixtures/
│   │   └── mini_rockyou.txt            # 10K contraseñas para tests rápidos
│   └── generator_test.rs
└── scripts/
    ├── download_rockyou.sh             # Descarga y verifica rockyou.txt
    ├── train_all.sh                    # Ejecuta todo el pipeline de entrenamiento
    └── benchmark.sh                    # Mide throughput de generación
```

---

## Pipeline de Entrenamiento (Python)

### `training/preprocess.py`

Limpieza masiva del dataset con Polars (mucho más rápido que pandas para 14M filas):

```python
import polars as pl

def preprocess(input_path: str, output_path: str) -> None:
    df = pl.scan_csv(input_path, has_header=False, separator="\n")
    df = (
        df
        .rename({"column_1": "password"})
        # Filtrar longitud 4-20 (fuera de rango = ruido)
        .filter(pl.col("password").str.len_chars().is_between(4, 20))
        # Solo ASCII imprimible
        .filter(pl.col("password").str.contains(r"^[\x20-\x7E]+$"))
        # Eliminar duplicados
        .unique(subset=["password"])
        # Shuffle antes de split
        .collect()
        .sample(fraction=1.0, shuffle=True, seed=42)
    )
    # Split 80/10/10
    n = len(df)
    df[:int(n*0.8)].write_csv(f"{output_path}/train.txt", include_header=False)
    df[int(n*0.8):int(n*0.9)].write_csv(f"{output_path}/val.txt", include_header=False)
    df[int(n*0.9):].write_csv(f"{output_path}/test.txt", include_header=False)
```

### `training/lstm_model.py`

```python
import torch
import torch.nn as nn

class PasswordLSTM(nn.Module):
    """
    LSTM carácter a carácter para generación de contraseñas.

    Arquitectura:
      Embedding(95, 128) → LSTM(128, 256, layers=2, dropout=0.3) → Linear(256, 95)

    Input:  secuencia de caracteres (índices en charset ASCII)
    Output: distribución de probabilidad sobre el siguiente carácter
    """
    CHARSET = [chr(i) for i in range(0x20, 0x7F)]  # 95 chars ASCII imprimibles
    VOCAB_SIZE = len(CHARSET)

    def __init__(self, embed_dim=128, hidden_dim=256, num_layers=2, dropout=0.3):
        super().__init__()
        self.embed   = nn.Embedding(self.VOCAB_SIZE + 2, embed_dim)  # +2: BOS, EOS
        self.lstm    = nn.LSTM(embed_dim, hidden_dim, num_layers,
                               batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_dim, self.VOCAB_SIZE + 2)

    def forward(self, x, hidden=None):
        emb = self.embed(x)
        out, hidden = self.lstm(emb, hidden)
        logits = self.fc(self.dropout(out))
        return logits, hidden
```

### `training/train_lstm.py`

```python
# Hiperparámetros principales
CONFIG = {
    "batch_size":    256,
    "seq_len":       20,       # longitud máxima de secuencia
    "embed_dim":     128,
    "hidden_dim":    256,
    "num_layers":    2,
    "dropout":       0.3,
    "lr":            3e-4,     # Adam con cosine annealing
    "epochs":        20,
    "clip_grad":     1.0,      # gradient clipping
    "device":        "cuda" if torch.cuda.is_available() else "cpu",
}

# Loop de entrenamiento con checkpoints cada época
# Métrica principal: perplexity en val set
# Early stopping si val_perplexity no mejora en 3 épocas
```

### `training/export_onnx.py`

```python
def export_to_onnx(checkpoint_path: str, output_path: str) -> None:
    model = PasswordLSTM.load_from_checkpoint(checkpoint_path)
    model.eval()

    dummy_input = torch.zeros(1, 10, dtype=torch.long)  # batch=1, seq=10

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        opset_version=17,
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq_len"},
            "logits":    {0: "batch", 1: "seq_len"},
        },
    )
    print(f"Modelo exportado: {output_path}")
    # Verificar con onnxruntime
    import onnxruntime as ort
    sess = ort.InferenceSession(output_path)
    print(f"Input:  {sess.get_inputs()[0].shape}")
    print(f"Output: {sess.get_outputs()[0].shape}")
```

### `training/train_markov.py`

```python
from collections import defaultdict
import json, math

def train_markov(wordlist_path: str, order: int = 3) -> dict:
    """
    Entrena una cadena de Markov de orden N sobre el dataset.
    Retorna tabla de transición: {contexto: {siguiente_char: log_prob}}
    """
    counts = defaultdict(lambda: defaultdict(int))

    with open(wordlist_path) as f:
        for password in f:
            password = password.strip()
            padded = "\x02" * order + password + "\x03"  # BOS + EOS tokens
            for i in range(order, len(padded)):
                context = padded[i-order:i]
                next_chr = padded[i]
                counts[context][next_chr] += 1

    # Normalizar a log-probabilidades (más estable numéricamente)
    table = {}
    for context, nexts in counts.items():
        total = sum(nexts.values())
        table[context] = {
            c: math.log(count / total)
            for c, count in nexts.items()
        }
    return table
```

---

## Motor de Generación en Rust

### `crates/generator/src/markov.rs`

Cadena de Markov en Rust puro — sin dependencias ML, ~500M chars/s:

```rust
use std::collections::HashMap;

pub struct MarkovChain {
    /// context (orden N) → Vec<(char_byte, log_prob)>
    table: HashMap<Vec<u8>, Vec<(u8, f32)>>,
    order: usize,
}

impl MarkovChain {
    /// Carga el modelo .bin generado por train_markov.py (serializado con bincode)
    pub fn load(path: &Path) -> Result<Self>;

    /// Genera una contraseña muestreando la cadena de Markov
    /// temperature > 1.0 = más diversidad; < 1.0 = más conservador
    pub fn generate(&self, rng: &mut impl Rng, temperature: f32, max_len: usize) -> String {
        let mut context: Vec<u8> = vec![0x02; self.order]; // BOS
        let mut result = String::new();

        loop {
            let next = self.sample_next(&context, rng, temperature);
            if next == 0x03 || result.len() >= max_len { break; }
            result.push(next as char);
            context = [&context[1..], &[next]].concat();
        }
        result
    }

    /// Muestreo con temperatura sobre log-probs
    fn sample_next(&self, context: &[u8], rng: &mut impl Rng, temp: f32) -> u8 {
        let probs = self.table.get(context).map(|v| v.as_slice()).unwrap_or(&[]);
        // softmax con temperatura + muestreo
        let max_log = probs.iter().map(|(_, p)| *p).fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = probs.iter()
            .map(|(_, lp)| ((lp - max_log) / temp).exp())
            .collect();
        let total: f32 = weights.iter().sum();
        let r = rng.gen::<f32>() * total;
        let mut acc = 0.0;
        for ((byte, _), w) in probs.iter().zip(&weights) {
            acc += w;
            if acc >= r { return *byte; }
        }
        probs.last().map(|(b, _)| *b).unwrap_or(b'a')
    }
}
```

### `crates/generator/src/lstm_inference.rs`

Inferencia ONNX en Rust con `ort`:

```rust
use ort::{Environment, Session, SessionBuilder, Value};
use ndarray::Array2;

pub struct LstmGenerator {
    session: Session,
    charset: Vec<u8>,       // 95 chars ASCII
    bos_id: i64,            // índice BOS (begin of sequence)
    eos_id: i64,            // índice EOS (end of sequence)
}

impl LstmGenerator {
    pub fn load(model_path: &Path) -> Result<Self> {
        let env = Environment::builder().with_name("smartguess").build()?.into_arc();
        let session = SessionBuilder::new(&env)?
            .with_optimization_level(ort::GraphOptimizationLevel::All)?
            .with_intra_threads(4)?
            .commit_from_file(model_path)?;
        Ok(Self { session, charset: (0x20u8..=0x7eu8).collect(), bos_id: 95, eos_id: 96 })
    }

    /// Genera una contraseña via muestreo autoregresivo (token a token)
    pub fn generate(&self, temperature: f32, max_len: usize) -> Result<String> {
        let mut tokens: Vec<i64> = vec![self.bos_id];
        let mut result = String::new();

        while result.len() < max_len {
            let input = Array2::from_shape_vec(
                (1, tokens.len()),
                tokens.clone(),
            )?;
            let outputs = self.session.run(ort::inputs!["input_ids" => input.view()]?)?;
            let logits = outputs["logits"].try_extract_tensor::<f32>()?;

            // Tomar logits del último token → softmax con temperatura → muestrear
            let last_logits = logits.slice(ndarray::s![0, -1, ..]);
            let next_token = self.sample(last_logits.as_slice().unwrap(), temperature);

            if next_token == self.eos_id as usize { break; }
            tokens.push(next_token as i64);
            result.push(self.charset[next_token] as char);
        }
        Ok(result)
    }
}
```

### `crates/generator/src/sampler.rs`

Estrategias de muestreo para controlar la distribución de candidatos:

```rust
pub enum SamplingStrategy {
    /// Máxima probabilidad en cada paso (menos diversidad, más "típico")
    Greedy,

    /// Top-K: solo muestra entre los K caracteres más probables
    /// K=5: muy conservador | K=20: moderado | K=95: equivale a random
    TopK { k: usize },

    /// Nucleus (top-p): acumula probabilidad hasta p_threshold
    /// p=0.9: 90% de la masa de probabilidad | muy usado en LLMs
    Nucleus { p: f32 },

    /// Temperature: escala los logits antes del softmax
    /// t=0.5: más conservador | t=1.0: distribución original | t=1.5: más aleatorio
    Temperature { t: f32 },
}
```

### `crates/generator/src/deduplicator.rs`

Bloom filter para evitar generar candidatos duplicados sin usar un HashSet (que consumiría GBs para 100M contraseñas):

```rust
use bloom::{BloomFilter, ASMS};

pub struct Deduplicator {
    filter: BloomFilter,
    /// Tasa de falsos positivos: 0.001 = 0.1% de candidatos válidos perdidos
    false_positive_rate: f64,
}

impl Deduplicator {
    /// Capacidad para N candidatos únicos con tasa de FP dada
    pub fn new(expected_items: usize, fp_rate: f64) -> Self;

    /// true = candidato nuevo (no visto antes), false = probable duplicado
    pub fn is_new(&mut self, candidate: &str) -> bool;
}
```

---

## Interfaz TUI / CLI

### Modos de generación

```
smartguess generate [OPCIONES]
```

| Flag                | Por defecto | Descripción                                             |
| ------------------- | ----------- | ------------------------------------------------------- |
| `--model <MODEL>`   | `markov`    | `markov` \| `lstm` \| `pattern` \| `hybrid`             |
| `--count <N>`       | `1000000`   | Número de candidatos a generar                          |
| `--temperature <T>` | `1.0`       | Temperatura de muestreo (0.5–2.0)                       |
| `--sampling <S>`    | `top-k`     | `greedy` \| `top-k` \| `nucleus` \| `temperature`       |
| `--top-k <K>`       | `10`        | K para muestreo top-k                                   |
| `--min-len <N>`     | `4`         | Longitud mínima de candidato                            |
| `--max-len <N>`     | `16`        | Longitud máxima de candidato                            |
| `--seed <TEXT>`     | ninguno     | Prefijo inicial para guiar la generación                |
| `--output <FILE>`   | stdout      | Archivo de salida (compatible con hashcat `--wordlist`) |
| `--no-dedup`        | desactivado | Desactiva el bloom filter (más rápido, más duplicados)  |
| `--quiet`           | desactivado | Solo candidatos, sin logs                               |

### Otros comandos

```bash
# Entrenar todos los modelos (ejecuta pipeline Python)
smartguess train --dataset data/raw/rockyou.txt --custom data/raw/custom.txt

# Evaluar calidad del modelo (perplexity + hitrate vs test set)
smartguess evaluate --model lstm --test data/processed/test.txt

# Info del modelo cargado
smartguess info --model markov

# Benchmark de throughput
smartguess bench --model hybrid --count 10000000
```

---

## Flujo Completo de Uso

### 1. Entrenamiento (una sola vez)

```bash
# Descargar rockyou
./scripts/download_rockyou.sh

# Preprocesar + entrenar todos los modelos
./scripts/train_all.sh
# Internamente ejecuta:
#   python training/preprocess.py
#   python training/train_lstm.py       (GPU recomendada, ~30min en RTX 3080)
#   python training/export_onnx.py
#   python training/train_markov.py     (CPU, ~5min)
#   python training/analyze_patterns.py (CPU, ~2min)
```

### 2. Generación de candidatos

```bash
# Generar 1M de candidatos con modelo híbrido → archivo wordlist
smartguess generate \
  --model hybrid \
  --count 1000000 \
  --temperature 0.9 \
  --output candidates.txt

# Generar con semilla (útil si se sabe el inicio de la contraseña)
smartguess generate --model lstm --seed "victor" --count 50000 --output victor_cands.txt
```

### 3. Integración con los crackers del workspace

```bash
# Integración directa con FastArchiveCrack (via pipe)
smartguess generate --model hybrid --count 5000000 --quiet \
  | fastarchivecrack crack secreto.zip --wordlist -

# Integración con zip_cracker_ultimate (wordlist externa)
smartguess generate --model markov --count 2000000 --output /tmp/cands.txt
./zip_cracker_ultimate/target/release/zip-cracker-ultimate \
  --input secreto.zip --wordlist /tmp/cands.txt

# Integración con Hashcat directamente
smartguess generate --model lstm --count 10000000 --output cands.txt
hashcat -m 13600 hash.txt cands.txt
```

---

## Arquitectura de Inferencia en Producción

```
training/train_lstm.py
  └── modelo PyTorch (.pt)
        └── training/export_onnx.py
              └── models/lstm_v1.onnx
                    └── crates/generator/src/lstm_inference.rs
                          └── [ORT Session → inferencia ~0.2ms/token]
                                └── salida buffereada → stdout / archivo

training/train_markov.py
  └── tabla de transición (.json)
        └── scripts/convert_markov.sh (json → bincode)
              └── models/markov_order3.bin
                    └── crates/generator/src/markov.rs
                          └── [HashMap lookup puro → ~2ns/token]
                                └── salida buffereada → stdout / archivo
```

---

## Dependencias

### Python (`pyproject.toml`)

| Paquete       | Versión | Uso                                |
| ------------- | ------- | ---------------------------------- |
| `torch`       | 2.2+    | Entrenamiento LSTM                 |
| `polars`      | 0.20+   | Preprocesamiento masivo            |
| `onnx`        | 1.16+   | Formato de exportación             |
| `onnxruntime` | 1.17+   | Verificación de exportación        |
| `numpy`       | 1.26+   | Operaciones tensoriales auxiliares |
| `tqdm`        | 4.x     | Progreso durante entrenamiento     |
| `matplotlib`  | 3.x     | Gráficas de loss / perplexity      |

### Rust (`Cargo.toml`)

| Crate                  | Versión | Uso                                        |
| ---------------------- | ------- | ------------------------------------------ |
| `ort`                  | 2.x     | ONNX Runtime bindings para inferencia LSTM |
| `ndarray`              | 0.15    | Tensores para input/output ONNX            |
| `clap`                 | 4.x     | CLI                                        |
| `rand`                 | 0.8     | Muestreo probabilístico                    |
| `bloom`                | 0.3     | Bloom filter para deduplicación eficiente  |
| `bincode`              | 1.x     | Serialización del modelo Markov            |
| `serde` + `serde_json` | 1.x     | Carga de patrones estadísticos             |
| `rayon`                | 1.x     | Generación paralela de candidatos          |
| `tracing`              | 0.1     | Logging estructurado                       |
| `anyhow`               | 1.x     | Error handling                             |
| `indicatif`            | 0.17    | Barra de progreso durante generación       |

---

## Métricas de Evaluación

| Métrica            | Descripción                                                  | Objetivo                       |
| ------------------ | ------------------------------------------------------------ | ------------------------------ |
| **Perplexity**     | Qué tan bien predice el modelo el test set                   | < 5.0 (LSTM bien entrenado)    |
| **Hit rate @1K**   | % de contraseñas del test set en los primeros 1K generados   | > 2%                           |
| **Hit rate @100K** | % de contraseñas del test set en los primeros 100K generados | > 15%                          |
| **Throughput**     | Candidatos generados por segundo                             | Markov: >5M/s \| LSTM: >200K/s |
| **Diversidad**     | % de candidatos únicos en una muestra de 1M                  | > 95%                          |
| **Longitud media** | Distribución de longitudes vs dataset original               | Similar a rockyou              |

---

## Comparativa de Modelos internos

| Modelo                                               | Throughput | Calidad    | Requiere GPU entrenamiento | Requiere GPU inferencia |
| ---------------------------------------------------- | ---------- | ---------- | -------------------------- | ----------------------- |
| Markov orden 2                                       | ~10M/s     | Baja       | No                         | No                      |
| Markov orden 3                                       | ~5M/s      | Media      | No                         | No                      |
| Markov orden 5                                       | ~2M/s      | Alta       | No                         | No                      |
| LSTM (ONNX, CPU)                                     | ~200K/s    | Muy alta   | Recomendado                | No                      |
| Patrones estadísticos                                | ~50M/s     | Media      | No                         | No                      |
| **Híbrido (20% LSTM + 30% Markov-5 + 50% Patrones)** | ~3M/s      | **Máxima** | Recomendado                | No                      |

---

## Limitaciones a Documentar

| Situación                         | Resultado                                                     |
| --------------------------------- | ------------------------------------------------------------- |
| Sin GPU para entrenar             | ✅ Funciona en CPU pero el LSTM tarda ~8h (vs ~30min con GPU) |
| Sin modelo entrenado              | ✅ Markov y Patrones no requieren entrenamiento previo        |
| Modelo ONNX no encontrado         | ⚠️ Cae a Markov automáticamente                               |
| Contraseñas en otros idiomas      | ⚠️ Baja calidad si rockyou no cubre el idioma                 |
| Contraseñas totalmente aleatorias | ❌ Ningún modelo las supera: igual que brute-force            |
| Passwords muy largas (>20 chars)  | ⚠️ LSTM pierde coherencia en secuencias largas                |

---

## Orden de Implementación Sugerido

```
Semana 1 → training/preprocess.py con Polars
           Filtrado, deduplicación, split 80/10/10 de rockyou

Semana 2 → training/train_markov.py + training/analyze_patterns.py
           Modelo Markov + patrones estadísticos (sin ML, más simple)

Semana 3 → crates/generator/src/markov.rs + pattern_expander.rs
           Motor Rust: generación de candidatos desde Markov y patrones

Semana 4 → training/lstm_model.py + training/train_lstm.py
           Definición y entrenamiento del LSTM con PyTorch

Semana 5 → training/export_onnx.py + training/evaluate.py
           Exportación a ONNX + métricas de calidad

Semana 6 → crates/generator/src/lstm_inference.rs
           Inferencia ONNX en Rust con ort

Semana 7 → crates/generator/src/sampler.rs + deduplicator.rs
           Estrategias de muestreo + bloom filter

Semana 8 → crates/smartguess-cli/ + integración con otros crackers
           CLI completa + pipe con FastArchiveCrack / zip_cracker_ultimate

Semana 9 → Tests + benchmark + scripts de entrenamiento + README
```
