//! lstm_inference.rs — Inferencia del LSTM exportado a ONNX mediante `ort`.
//!
//! Carga models/lstm_v1.onnx y genera contraseñas de forma autoregresiva
//! (token a token) con ~200K candidatos/s en CPU.

use std::path::Path;

use anyhow::{Context, Result};
use ndarray::{Array2, s};
use ort::{GraphOptimizationLevel, Session};

use crate::sampler::SamplingStrategy;

/// Vocabulario: 95 chars ASCII imprimibles + BOS + EOS
const CHARSET: [u8; 95] = {
    let mut arr = [0u8; 95];
    let mut i = 0usize;
    let mut b = 0x20u8;
    while b <= 0x7e {
        arr[i] = b;
        i += 1;
        b += 1;
    }
    arr
};

const VOCAB_SIZE: usize = 95;
const BOS_ID:     i64   = 95;
const EOS_ID:     i64   = 96;

fn idx_to_char(idx: usize) -> Option<char> {
    CHARSET.get(idx).map(|&b| b as char)
}

/// Generador LSTM usando ONNX Runtime.
pub struct LstmGenerator {
    session: Session,
}

impl LstmGenerator {
    /// Carga el modelo ONNX desde disco.
    pub fn load(model_path: &Path) -> Result<Self> {
        let session = Session::builder()
            .context("Fallo al crear el builder de sesión ORT")?
            .with_optimization_level(GraphOptimizationLevel::All)
            .context("Fallo al configurar nivel de optimización")?
            .with_intra_threads(4)
            .context("Fallo al configurar hilos de inferencia")?
            .commit_from_file(model_path)
            .with_context(|| format!("No se encontró el modelo ONNX: {}", model_path.display()))?;

        tracing::info!("LSTM ONNX cargado desde {}", model_path.display());
        Ok(LstmGenerator { session })
    }

    /// Genera una contraseña de forma autoregresiva.
    ///
    /// # Args
    /// - `seed`:        Prefijo inicial (puede ser vacío)
    /// - `temperature`: Temperatura de muestreo
    /// - `max_len`:     Longitud máxima de la contraseña generada
    /// - `strategy`:    Estrategia de muestreo (greedy, top-k, nucleus, temperature)
    pub fn generate(
        &self,
        seed:        &str,
        temperature: f32,
        max_len:     usize,
        strategy:    &SamplingStrategy,
    ) -> Result<String> {
        // Inicializar tokens con BOS + seed
        let mut tokens: Vec<i64> = Vec::with_capacity(max_len + 2);
        tokens.push(BOS_ID);
        for b in seed.bytes() {
            if b >= 0x20 && b <= 0x7e {
                tokens.push((b - 0x20) as i64);
            }
        }

        let mut result = String::from(seed);

        while result.len() < max_len {
            let seq_len = tokens.len();
            let input = Array2::from_shape_vec(
                (1, seq_len),
                tokens.clone(),
            )
            .context("Fallo al construir tensor de entrada")?;

            let outputs = self
                .session
                .run(ort::inputs!["input_ids" => input.view()]
                    .context("Fallo al construir inputs ORT")?)
                .context("Fallo durante inferencia ORT")?;

            let logits = outputs["logits"]
                .try_extract_tensor::<f32>()
                .context("Fallo al extraer tensor de logits")?;

            // Logits del último token: shape [1, seq_len, vocab_size] → [vocab_size]
            let last_logits = logits.slice(s![0, seq_len - 1, ..]);
            let logits_slice = last_logits.as_slice().context("Logits no son contiguos")?;

            let next_token = strategy.sample(logits_slice, temperature) as i64;

            if next_token == EOS_ID {
                break;
            }

            tokens.push(next_token);
            if let Some(c) = idx_to_char(next_token as usize) {
                result.push(c);
            }
        }

        Ok(result)
    }
}
