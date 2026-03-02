//! cli.rs — Definición de la interfaz de línea de comandos con clap.

use std::path::PathBuf;

use clap::{Parser, Subcommand};

use shared::{ModelKind, SamplingKind};

/// SmartGuess AI — Generador inteligente de contraseñas para auditorías de seguridad.
#[derive(Debug, Parser)]
#[command(
    name    = "smartguess",
    version = env!("CARGO_PKG_VERSION"),
    about   = "Generador de candidatos de contraseñas basado en ML y estadística",
    long_about = None,
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,

    /// Directorio donde se encuentran los modelos entrenados.
    #[arg(long, global = true, default_value = "models", env = "SMARTGUESS_MODELS_DIR")]
    pub models_dir: PathBuf,

    /// No mostrar logs de progreso (solo candidatos en stdout).
    #[arg(long, global = true, default_value_t = false)]
    pub quiet: bool,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Genera candidatos de contraseñas.
    Generate(GenerateArgs),

    /// Entrena todos los modelos ejecutando el pipeline Python.
    Train(TrainArgs),

    /// Evalúa la calidad de un modelo (perplexity, hit rate).
    Evaluate(EvaluateArgs),

    /// Muestra información del modelo cargado.
    Info(InfoArgs),

    /// Mide el throughput de generación.
    Bench(BenchArgs),
}

// ──────────────────────────── Subcomandos ───────────────────────────────────

/// Argumentos del subcomando `generate`.
#[derive(Debug, Parser)]
pub struct GenerateArgs {
    /// Modelo a usar para la generación.
    #[arg(long, default_value = "markov")]
    pub model: ModelKind,

    /// Número de candidatos a generar.
    #[arg(long, short = 'n', default_value_t = 1_000_000)]
    pub count: usize,

    /// Temperatura de muestreo (0.5 = conservador, 1.0 = normal, 1.5 = diverso).
    #[arg(long, default_value_t = 1.0)]
    pub temperature: f32,

    /// Estrategia de muestreo.
    #[arg(long, default_value = "top-k")]
    pub sampling: SamplingKind,

    /// K para muestreo top-k.
    #[arg(long, default_value_t = 10)]
    pub top_k: usize,

    /// Longitud mínima del candidato.
    #[arg(long, default_value_t = 4)]
    pub min_len: usize,

    /// Longitud máxima del candidato.
    #[arg(long, default_value_t = 16)]
    pub max_len: usize,

    /// Prefijo inicial para guiar la generación.
    #[arg(long)]
    pub seed: Option<String>,

    /// Archivo de salida. Si se omite, escribe a stdout.
    #[arg(long, short = 'o')]
    pub output: Option<PathBuf>,

    /// Desactiva el bloom filter de deduplicación (más rápido, más duplicados).
    #[arg(long, default_value_t = false)]
    pub no_dedup: bool,
}

/// Argumentos del subcomando `train`.
#[derive(Debug, Parser)]
pub struct TrainArgs {
    /// Ruta al dataset principal (ej: data/raw/rockyou.txt).
    #[arg(long, default_value = "data/raw/rockyou.txt")]
    pub dataset: PathBuf,

    /// Ruta al wordlist personalizado del usuario.
    #[arg(long)]
    pub custom: Option<PathBuf>,

    /// Solo entrenar los modelos sin ML (Markov + Patrones).
    #[arg(long, default_value_t = false)]
    pub no_lstm: bool,
}

/// Argumentos del subcomando `evaluate`.
#[derive(Debug, Parser)]
pub struct EvaluateArgs {
    /// Modelo a evaluar.
    #[arg(long, default_value = "markov")]
    pub model: ModelKind,

    /// Archivo de test.
    #[arg(long, default_value = "data/processed/test.txt")]
    pub test: PathBuf,

    /// Calcular hit rate (requiere generar candidatos, puede ser lento).
    #[arg(long, default_value_t = false)]
    pub hit_rate: bool,
}

/// Argumentos del subcomando `info`.
#[derive(Debug, Parser)]
pub struct InfoArgs {
    /// Modelo del que mostrar información.
    #[arg(long, default_value = "markov")]
    pub model: ModelKind,
}

/// Argumentos del subcomando `bench`.
#[derive(Debug, Parser)]
pub struct BenchArgs {
    /// Modelo a evaluar.
    #[arg(long, default_value = "hybrid")]
    pub model: ModelKind,

    /// Número de candidatos para el benchmark.
    #[arg(long, default_value_t = 10_000_000)]
    pub count: usize,
}
