//! markov.rs — Cadena de Markov en Rust puro para generación de contraseñas.
//!
//! Implementa una cadena de Markov de orden N entrenada sobre datasets de
//! contraseñas reales. Throughput aproximado: ~5M candidatos/s en un core.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use rand::Rng;
use serde::{Deserialize, Serialize};

const BOS: u8 = 0x02;   // begin-of-sequence
const EOS: u8 = 0x03;   // end-of-sequence

/// Tabla de transición: contexto (N bytes) → Vec<(siguiente_byte, log_prob)>
/// Cargada desde el archivo .bin generado por training/train_markov.py → convert step.
#[derive(Debug, Serialize, Deserialize)]
pub struct MarkovChain {
    /// Mapa de contexto → distribución de caracteres siguientes.
    /// Ordenada por probabilidad descendente para muestreo eficiente.
    table: HashMap<Vec<u8>, Vec<(u8, f32)>>,
    /// Orden de la cadena (longitud del contexto)
    pub order: usize,
}

impl MarkovChain {
    /// Carga la cadena de Markov desde un archivo bincode (.bin).
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("No se encontró el modelo Markov: {}", path.display()))?;
        let chain: MarkovChain = bincode::deserialize(&bytes)
            .context("Fallo al deserializar el modelo Markov (bincode)")?;
        tracing::info!("Markov orden={} cargado ({} contextos)", chain.order, chain.table.len());
        Ok(chain)
    }

    /// Guarda la cadena en formato bincode.
    pub fn save(&self, path: &Path) -> Result<()> {
        let bytes = bincode::serialize(self).context("Fallo al serializar el modelo Markov")?;
        std::fs::write(path, bytes)?;
        Ok(())
    }

    /// Construye una cadena de Markov desde un iterador de contraseñas (para tests).
    pub fn build_from_iter<I: Iterator<Item = String>>(passwords: I, order: usize) -> Self {
        use std::collections::HashMap as M;

        let mut counts: M<Vec<u8>, M<u8, u32>> = M::new();

        for password in passwords {
            let mut padded: Vec<u8> = vec![BOS; order];
            padded.extend_from_slice(password.as_bytes());
            padded.push(EOS);

            for i in order..padded.len() {
                let ctx = padded[i - order..i].to_vec();
                *counts.entry(ctx).or_default().entry(padded[i]).or_insert(0) += 1;
            }
        }

        let table = counts
            .into_iter()
            .map(|(ctx, nexts)| {
                let total: f32 = nexts.values().map(|&c| c as f32).sum::<f32>() + nexts.len() as f32;
                let mut dist: Vec<(u8, f32)> = nexts
                    .into_iter()
                    .map(|(b, c)| (b, ((c as f32 + 1.0) / total).ln()))
                    .collect();
                // Ordenar por probabilidad descendente
                dist.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                (ctx, dist)
            })
            .collect();

        MarkovChain { table, order }
    }

    /// Genera una contraseña muestreando la cadena.
    ///
    /// - `temperature` > 1.0 → más diversidad (distribución más plana)
    /// - `temperature` < 1.0 → más conservador (distribución más afilada)
    pub fn generate(&self, rng: &mut impl Rng, temperature: f32, max_len: usize) -> String {
        let mut context: Vec<u8> = vec![BOS; self.order];
        let mut result = Vec::with_capacity(max_len);

        loop {
            let next = self.sample_next(&context, rng, temperature);
            if next == EOS || result.len() >= max_len {
                break;
            }
            result.push(next);
            // Desplazar ventana de contexto
            context.drain(0..1);
            context.push(next);
        }

        String::from_utf8_lossy(&result).into_owned()
    }

    /// Genera comenzando con un prefijo (seed).
    pub fn generate_with_seed(
        &self,
        seed: &str,
        rng: &mut impl Rng,
        temperature: f32,
        max_len: usize,
    ) -> String {
        let seed_bytes = seed.as_bytes();
        let mut result = seed_bytes.to_vec();

        // Inicializar contexto: últimos `order` bytes del seed (o BOS si es corto)
        let mut context: Vec<u8> = if seed_bytes.len() >= self.order {
            seed_bytes[seed_bytes.len() - self.order..].to_vec()
        } else {
            let mut ctx = vec![BOS; self.order - seed_bytes.len()];
            ctx.extend_from_slice(seed_bytes);
            ctx
        };

        while result.len() < max_len {
            let next = self.sample_next(&context, rng, temperature);
            if next == EOS {
                break;
            }
            result.push(next);
            context.drain(0..1);
            context.push(next);
        }

        String::from_utf8_lossy(&result).into_owned()
    }

    /// Muestreo con temperatura sobre log-probabilidades.
    fn sample_next(&self, context: &[u8], rng: &mut impl Rng, temperature: f32) -> u8 {
        let Some(dist) = self.table.get(context) else {
            // Contexto no visto: devolver EOS para terminar la secuencia
            return EOS;
        };

        if dist.is_empty() {
            return EOS;
        }

        // Greedy si temperatura muy baja
        if temperature < 1e-3 {
            return dist[0].0;
        }

        // Softmax con temperatura sobre log-probs
        let max_lp = dist.iter().map(|(_, lp)| *lp).fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = dist
            .iter()
            .map(|(_, lp)| ((lp - max_lp) / temperature).exp())
            .collect();

        let total: f32 = weights.iter().sum();
        let mut r = rng.gen::<f32>() * total;

        for ((byte, _), w) in dist.iter().zip(&weights) {
            r -= w;
            if r <= 0.0 {
                return *byte;
            }
        }

        // Fallback al último elemento
        dist.last().map(|(b, _)| *b).unwrap_or(EOS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::SmallRng;

    fn build_test_chain() -> MarkovChain {
        let passwords = vec!["password".to_string(), "password123".to_string(), "qwerty".to_string()];
        MarkovChain::build_from_iter(passwords.into_iter(), 3)
    }

    #[test]
    fn generates_non_empty() {
        let chain = build_test_chain();
        let mut rng = SmallRng::seed_from_u64(42);
        let candidate = chain.generate(&mut rng, 1.0, 16);
        assert!(!candidate.is_empty());
    }

    #[test]
    fn respects_max_len() {
        let chain = build_test_chain();
        let mut rng = SmallRng::seed_from_u64(0);
        for _ in 0..100 {
            let c = chain.generate(&mut rng, 1.0, 8);
            assert!(c.len() <= 8, "longitud={}", c.len());
        }
    }
}
