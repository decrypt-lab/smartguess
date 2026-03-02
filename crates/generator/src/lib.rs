//! generator — Motor de generación de candidatos de contraseñas.
//!
//! Re-exporta todos los módulos públicos del crate para uso desde smartguess-cli.

pub mod deduplicator;
pub mod lstm_inference;
pub mod markov;
pub mod output;
pub mod pattern_expander;
pub mod sampler;

use std::path::Path;

use anyhow::Result;
use rand::rngs::SmallRng;
use rand::SeedableRng;
use shared::{GenerationConfig, ModelKind};

use crate::deduplicator::Deduplicator;
use crate::output::CandidateWriter;
use crate::sampler::SamplingStrategy;

/// Punto de entrada principal: genera `cfg.count` candidatos según la configuración.
pub fn run_generation(cfg: &GenerationConfig, models_dir: &Path, output: CandidateWriter) -> Result<u64> {
    let mut rng = SmallRng::from_entropy();
    let mut dedup = if cfg.no_dedup {
        None
    } else {
        Some(Deduplicator::new(cfg.count, 0.001))
    };

    let strategy = SamplingStrategy::from_config(cfg);

    let mut writer  = output;
    let mut written = 0u64;

    match cfg.model {
        ModelKind::Markov => {
            let model_path = models_dir.join("markov_order3.bin");
            let markov = markov::MarkovChain::load(&model_path)?;
            while written < cfg.count as u64 {
                let candidate = markov.generate(&mut rng, cfg.temperature, cfg.max_len);
                if candidate.len() < cfg.min_len || candidate.len() > cfg.max_len {
                    continue;
                }
                if let Some(ref mut d) = dedup {
                    if !d.is_new(&candidate) {
                        continue;
                    }
                }
                writer.write(&candidate)?;
                written += 1;
            }
        }
        ModelKind::Lstm => {
            let model_path = models_dir.join("lstm_v1.onnx");
            let lstm = lstm_inference::LstmGenerator::load(&model_path)?;
            while written < cfg.count as u64 {
                let seed = cfg.seed.as_deref().unwrap_or("");
                let candidate = lstm.generate(seed, cfg.temperature, cfg.max_len, &strategy)?;
                if candidate.len() < cfg.min_len {
                    continue;
                }
                if let Some(ref mut d) = dedup {
                    if !d.is_new(&candidate) {
                        continue;
                    }
                }
                writer.write(&candidate)?;
                written += 1;
            }
        }
        ModelKind::Pattern => {
            let model_path = models_dir.join("patterns.json");
            let expander = pattern_expander::PatternExpander::load(&model_path)?;
            while written < cfg.count as u64 {
                let candidate = expander.generate(&mut rng, cfg.min_len, cfg.max_len);
                if let Some(ref mut d) = dedup {
                    if !d.is_new(&candidate) {
                        continue;
                    }
                }
                writer.write(&candidate)?;
                written += 1;
            }
        }
        ModelKind::Hybrid => {
            // 50% patrones + 30% Markov + 20% LSTM
            let markov_path  = models_dir.join("markov_order3.bin");
            let lstm_path    = models_dir.join("lstm_v1.onnx");
            let pattern_path = models_dir.join("patterns.json");

            let markov   = markov::MarkovChain::load(&markov_path).ok();
            let lstm      = lstm_inference::LstmGenerator::load(&lstm_path).ok();
            let expander  = pattern_expander::PatternExpander::load(&pattern_path)?;

            let mut i = 0u64;
            while written < cfg.count as u64 {
                let candidate = match i % 10 {
                    0 | 1 => {
                        // 20% LSTM (si disponible)
                        if let Some(ref l) = lstm {
                            let seed = cfg.seed.as_deref().unwrap_or("");
                            l.generate(seed, cfg.temperature, cfg.max_len, &strategy).unwrap_or_default()
                        } else {
                            expander.generate(&mut rng, cfg.min_len, cfg.max_len)
                        }
                    }
                    2 | 3 | 4 => {
                        // 30% Markov (si disponible)
                        if let Some(ref m) = markov {
                            m.generate(&mut rng, cfg.temperature, cfg.max_len)
                        } else {
                            expander.generate(&mut rng, cfg.min_len, cfg.max_len)
                        }
                    }
                    _ => expander.generate(&mut rng, cfg.min_len, cfg.max_len), // 50% patrones
                };

                i += 1;
                if candidate.len() < cfg.min_len || candidate.len() > cfg.max_len {
                    continue;
                }
                if let Some(ref mut d) = dedup {
                    if !d.is_new(&candidate) {
                        continue;
                    }
                }
                writer.write(&candidate)?;
                written += 1;
            }
        }
    }

    writer.flush()?;
    Ok(written)
}
