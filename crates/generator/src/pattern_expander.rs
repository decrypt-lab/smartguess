//! pattern_expander.rs — Genera candidatos expandiendo patrones estadísticos.
//!
//! Carga models/patterns.json (generado por training/analyze_patterns.py) y
//! muestrea patrones según su frecuencia real en el dataset.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use rand::Rng;
use serde::Deserialize;

// ─────────────────────────── Tipos del JSON ─────────────────────────────────

#[derive(Debug, Deserialize)]
struct PatternsJson {
    top_patterns: Vec<PatternEntry>,
    length_distribution: HashMap<String, u64>,
    rates: Rates,
    top_suffixes: Vec<SuffixEntry>,
}

#[derive(Debug, Deserialize)]
struct PatternEntry {
    pattern: String,
    #[allow(dead_code)]
    count: u64,
    pct: f64,
}

#[derive(Debug, Deserialize)]
struct Rates {
    year_suffix:   f64,
    digit_suffix:  f64,
    symbol_suffix: f64,
    leet:          f64,
}

#[derive(Debug, Deserialize)]
struct SuffixEntry {
    suffix: String,
    count:  u64,
}

// ──────────────────────────── Expansor ──────────────────────────────────────

/// Expande patrones estadísticos para generar candidatos realistas.
pub struct PatternExpander {
    /// (patrón_morfológico, peso_acumulado)
    pattern_weights: Vec<(String, f64)>,
    /// Distribución de longitudes: longitud → peso
    length_weights:  Vec<(usize, f64)>,
    /// Sufijos más comunes (para patrones [word][suffix])
    common_suffixes:  Vec<(String, f64)>,
    rates: Rates,
}

impl PatternExpander {
    /// Carga el expander desde models/patterns.json.
    pub fn load(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("No se encontró patterns.json: {}", path.display()))?;
        let data: PatternsJson = serde_json::from_str(&content)
            .context("Fallo al parsear patterns.json")?;

        // Construir pesos acumulados para patrones
        let mut acc = 0.0;
        let pattern_weights: Vec<(String, f64)> = data
            .top_patterns
            .iter()
            .map(|p| {
                acc += p.pct;
                (p.pattern.clone(), acc)
            })
            .collect();

        // Pesos acumulados para longitudes
        let mut len_entries: Vec<(usize, u64)> = data
            .length_distribution
            .iter()
            .map(|(k, v)| (k.parse::<usize>().unwrap_or(8), *v))
            .collect();
        len_entries.sort_by_key(|(l, _)| *l);
        let total_len: f64 = len_entries.iter().map(|(_, c)| *c as f64).sum();
        let mut lacc = 0.0;
        let length_weights: Vec<(usize, f64)> = len_entries
            .iter()
            .map(|(l, c)| {
                lacc += *c as f64 / total_len * 100.0;
                (*l, lacc)
            })
            .collect();

        // Sufijos comunes
        let total_suf: f64 = data.top_suffixes.iter().map(|s| s.count as f64).sum();
        let mut sacc = 0.0;
        let common_suffixes: Vec<(String, f64)> = data
            .top_suffixes
            .iter()
            .map(|s| {
                sacc += s.count as f64 / total_suf * 100.0;
                (s.suffix.clone(), sacc)
            })
            .collect();

        tracing::info!("PatternExpander cargado ({} patrones)", pattern_weights.len());
        Ok(PatternExpander { pattern_weights, length_weights, common_suffixes, rates: data.rates })
    }

    /// Genera un candidato muestreando los patrones y distribuciones reales del dataset.
    pub fn generate(&self, rng: &mut impl Rng, min_len: usize, max_len: usize) -> String {
        let target_len = self.sample_length(rng, min_len, max_len);
        let pattern    = self.sample_pattern(rng);

        self.expand_pattern(&pattern, target_len, rng)
    }

    // ── Internos ────────────────────────────────────────────────────────────

    fn sample_length(&self, rng: &mut impl Rng, min_len: usize, max_len: usize) -> usize {
        let r = rng.gen::<f64>() * 100.0;
        let len = self
            .length_weights
            .iter()
            .find(|(_, w)| *w >= r)
            .map(|(l, _)| *l)
            .unwrap_or(8);

        len.clamp(min_len, max_len)
    }

    fn sample_pattern<'a>(&'a self, rng: &mut impl Rng) -> &'a str {
        let r = rng.gen::<f64>() * 100.0;
        self.pattern_weights
            .iter()
            .find(|(_, w)| *w >= r)
            .map(|(p, _)| p.as_str())
            .unwrap_or("lD")
    }

    fn sample_suffix<'a>(&'a self, rng: &mut impl Rng) -> &'a str {
        let r = rng.gen::<f64>() * 100.0;
        self.common_suffixes
            .iter()
            .find(|(_, w)| *w >= r)
            .map(|(s, _)| s.as_str())
            .unwrap_or("1")
    }

    /// Expande un patrón morfológico en una contraseña concreta.
    ///
    /// Patrón: secuencia de categorías ('l'=lower, 'u'=upper, 'D'=digit, 'S'=symbol)
    fn expand_pattern(&self, pattern: &str, target_len: usize, rng: &mut impl Rng) -> String {
        // Calcular cuántos chars generar por categoría
        let cats: Vec<char> = pattern.chars().collect();
        let n = cats.len();
        if n == 0 {
            return random_lowercase(rng, target_len);
        }

        let base_per_cat = (target_len / n).max(1);
        let remainder    = target_len.saturating_sub(base_per_cat * n);

        let mut result = String::with_capacity(target_len + 4);

        for (i, &cat) in cats.iter().enumerate() {
            let count = base_per_cat + if i == n - 1 { remainder } else { 0 };
            match cat {
                'l' => result.push_str(&random_lowercase(rng, count)),
                'u' => result.push_str(&random_uppercase(rng, count)),
                'D' => result.push_str(&random_digits(rng, count)),
                'S' => result.push_str(&random_symbols(rng, count)),
                _   => result.push_str(&random_lowercase(rng, count)),
            }
        }

        result
    }
}

// ──────────────────────────── Generadores de chars ──────────────────────────

const LOWER:   &[u8] = b"abcdefghijklmnopqrstuvwxyz";
const UPPER:   &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const DIGITS:  &[u8] = b"0123456789";
const SYMBOLS: &[u8] = b"!@#$%^&*-_+=.?";

fn random_from(rng: &mut impl Rng, charset: &[u8], n: usize) -> String {
    (0..n).map(|_| charset[rng.gen_range(0..charset.len())] as char).collect()
}

fn random_lowercase(rng: &mut impl Rng, n: usize) -> String { random_from(rng, LOWER, n) }
fn random_uppercase(rng: &mut impl Rng, n: usize) -> String { random_from(rng, UPPER, n) }
fn random_digits(rng: &mut impl Rng, n: usize)    -> String { random_from(rng, DIGITS, n) }
fn random_symbols(rng: &mut impl Rng, n: usize)   -> String { random_from(rng, SYMBOLS, n) }

#[cfg(test)]
mod tests {
    // Los tests del expander requieren models/patterns.json.
    // Se usan fixtures en tests/generator_test.rs.
}
