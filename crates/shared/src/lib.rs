//! shared — Tipos compartidos entre los crates del workspace SmartGuess.

use serde::{Deserialize, Serialize};

// ─────────────────────────────── Modelos ────────────────────────────────────

/// Identificadores de los modelos de generación disponibles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelKind {
    /// Cadena de Markov (Rust puro, ~5M candidatos/s)
    Markov,
    /// LSTM via ONNX Runtime (~200K candidatos/s)
    Lstm,
    /// Expansión de patrones estadísticos (~50M candidatos/s)
    Pattern,
    /// Combinación de los tres modelos (máxima calidad)
    Hybrid,
}

impl std::fmt::Display for ModelKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelKind::Markov  => write!(f, "markov"),
            ModelKind::Lstm    => write!(f, "lstm"),
            ModelKind::Pattern => write!(f, "pattern"),
            ModelKind::Hybrid  => write!(f, "hybrid"),
        }
    }
}

impl std::str::FromStr for ModelKind {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "markov"  => Ok(ModelKind::Markov),
            "lstm"    => Ok(ModelKind::Lstm),
            "pattern" => Ok(ModelKind::Pattern),
            "hybrid"  => Ok(ModelKind::Hybrid),
            other     => Err(format!("Modelo desconocido: '{other}'. Usa: markov|lstm|pattern|hybrid")),
        }
    }
}

// ──────────────────────────── Configuración ─────────────────────────────────

/// Parámetros de generación compartidos entre la CLI y el motor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationConfig {
    pub model:       ModelKind,
    pub count:       usize,
    pub temperature: f32,
    pub sampling:    SamplingKind,
    pub top_k:       usize,
    pub min_len:     usize,
    pub max_len:     usize,
    pub seed:        Option<String>,
    pub no_dedup:    bool,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            model:       ModelKind::Markov,
            count:       1_000_000,
            temperature: 1.0,
            sampling:    SamplingKind::TopK,
            top_k:       10,
            min_len:     4,
            max_len:     16,
            seed:        None,
            no_dedup:    false,
        }
    }
}

// ──────────────────────────── Estrategias de muestreo ───────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SamplingKind {
    Greedy,
    TopK,
    Nucleus,
    Temperature,
}

impl std::fmt::Display for SamplingKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SamplingKind::Greedy      => write!(f, "greedy"),
            SamplingKind::TopK        => write!(f, "top-k"),
            SamplingKind::Nucleus     => write!(f, "nucleus"),
            SamplingKind::Temperature => write!(f, "temperature"),
        }
    }
}

impl std::str::FromStr for SamplingKind {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "greedy"      => Ok(SamplingKind::Greedy),
            "top-k"       => Ok(SamplingKind::TopK),
            "nucleus"     => Ok(SamplingKind::Nucleus),
            "temperature" => Ok(SamplingKind::Temperature),
            other         => Err(format!("Sampling desconocido: '{other}'")),
        }
    }
}

// ──────────────────────────────── Errores ───────────────────────────────────

#[derive(Debug, thiserror::Error)]
pub enum SmartGuessError {
    #[error("Modelo no encontrado: {0}")]
    ModelNotFound(String),

    #[error("Error de IO: {0}")]
    Io(#[from] std::io::Error),

    #[error("Error de serialización: {0}")]
    Serialization(String),

    #[error("Error de inferencia ONNX: {0}")]
    OnnxInference(String),
}

pub type Result<T> = std::result::Result<T, SmartGuessError>;
