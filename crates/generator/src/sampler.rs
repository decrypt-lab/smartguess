//! sampler.rs — Estrategias de muestreo para controlar la distribución de candidatos.

use rand::Rng;
use shared::{GenerationConfig, SamplingKind};

/// Estrategias de muestreo para aplicar sobre logits de un modelo generativo.
#[derive(Debug, Clone)]
pub enum SamplingStrategy {
    /// Máxima probabilidad en cada paso (menor diversidad, más "típico").
    Greedy,

    /// Top-K: muestrea únicamente entre los K tokens más probables.
    /// - K=5:  muy conservador
    /// - K=20: moderado
    /// - K=95: equivalente a distribución completa
    TopK { k: usize },

    /// Nucleus (top-p): acumula masa de probabilidad hasta p_threshold.
    /// - p=0.9 incluye el 90% de la masa de probabilidad (muy usado en LLMs)
    Nucleus { p: f32 },

    /// Temperature pura: escala logits antes del softmax.
    /// - t < 1.0: distribución más afilada (más conservador)
    /// - t = 1.0: distribución original
    /// - t > 1.0: distribución más plana (más creativo)
    Temperature { t: f32 },
}

impl SamplingStrategy {
    /// Construye la estrategia a partir de la configuración de la CLI.
    pub fn from_config(cfg: &GenerationConfig) -> Self {
        match cfg.sampling {
            SamplingKind::Greedy      => SamplingStrategy::Greedy,
            SamplingKind::TopK        => SamplingStrategy::TopK { k: cfg.top_k },
            SamplingKind::Nucleus     => SamplingStrategy::Nucleus { p: 0.9 },
            SamplingKind::Temperature => SamplingStrategy::Temperature { t: cfg.temperature },
        }
    }

    /// Aplica la estrategia sobre un slice de logits y retorna el índice del token elegido.
    ///
    /// # Args
    /// - `logits`:      Puntuaciones crudas antes del softmax (shape: [vocab_size])
    /// - `temperature`: Temperatura adicional (ignorada si la estrategia tiene la propia)
    pub fn sample(&self, logits: &[f32], temperature: f32) -> usize {
        match self {
            SamplingStrategy::Greedy => {
                logits
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(i, _)| i)
                    .unwrap_or(0)
            }

            SamplingStrategy::TopK { k } => {
                let scaled = scale_logits(logits, temperature);
                let probs  = softmax(&scaled);

                // Top-k: conservar solo los k mayores
                let mut indexed: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
                indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                indexed.truncate(*k);

                let total: f32 = indexed.iter().map(|(_, p)| p).sum();
                multinomial_sample(&indexed, total)
            }

            SamplingStrategy::Nucleus { p } => {
                let scaled = scale_logits(logits, temperature);
                let probs  = softmax(&scaled);

                let mut indexed: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
                indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

                // Acumular hasta cubrir la masa p
                let mut acc = 0.0f32;
                let nucleus: Vec<(usize, f32)> = indexed
                    .into_iter()
                    .take_while(|(_, pr)| {
                        if acc < *p {
                            acc += pr;
                            true
                        } else {
                            false
                        }
                    })
                    .collect();

                let total: f32 = nucleus.iter().map(|(_, pr)| pr).sum();
                multinomial_sample(&nucleus, total)
            }

            SamplingStrategy::Temperature { t } => {
                let eff_temp = if *t < 1e-3 { 1e-3 } else { *t };
                let scaled = scale_logits(logits, eff_temp);
                let probs  = softmax(&scaled);
                let indexed: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
                let total: f32 = probs.iter().sum();
                multinomial_sample(&indexed, total)
            }
        }
    }
}

// ──────────────────────────── Utilidades ────────────────────────────────────

fn scale_logits(logits: &[f32], temperature: f32) -> Vec<f32> {
    let t = if temperature < 1e-6 { 1e-6 } else { temperature };
    logits.iter().map(|&l| l / t).collect()
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|e| e / sum).collect()
}

fn multinomial_sample(indexed: &[(usize, f32)], total: f32) -> usize {
    use rand::thread_rng;
    let r = thread_rng().gen::<f32>() * total;
    let mut acc = 0.0f32;
    for &(idx, p) in indexed {
        acc += p;
        if acc >= r {
            return idx;
        }
    }
    indexed.last().map(|(i, _)| *i).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_argmax() {
        let logits = vec![0.1f32, 5.0, 0.3, 0.2];
        let s = SamplingStrategy::Greedy;
        assert_eq!(s.sample(&logits, 1.0), 1);
    }

    #[test]
    fn top_k_within_bounds() {
        let logits = vec![1.0f32; 95];
        let s = SamplingStrategy::TopK { k: 5 };
        let idx = s.sample(&logits, 1.0);
        assert!(idx < 95);
    }
}
