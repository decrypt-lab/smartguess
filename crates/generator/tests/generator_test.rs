//! crates/generator/tests/generator_test.rs
//! Tests de integración para el motor de generación.
//! Ejecutar: cargo test -p generator

use generator::deduplicator::Deduplicator;
use generator::markov::MarkovChain;
use generator::sampler::SamplingStrategy;

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/mini_rockyou.txt");

// ─────────────────────────── Utilidad ───────────────────────────────────────

fn build_markov(order: usize) -> MarkovChain {
    use std::io::BufRead;
    let passwords: Vec<String> = std::io::BufReader::new(
        std::fs::File::open(FIXTURE).expect("mini_rockyou.txt no encontrado"),
    )
    .lines()
    .filter_map(|l| l.ok())
    .filter(|l| !l.is_empty())
    .collect();
    MarkovChain::build_from_iter(passwords.into_iter(), order)
}

// ─────────────────────────── Markov ─────────────────────────────────────────

#[test]
fn markov_generates_non_empty() {
    use rand::SeedableRng;
    let chain = build_markov(3);
    let mut rng = rand::rngs::SmallRng::seed_from_u64(42);
    let candidates: Vec<_> = (0..100).map(|_| chain.generate(&mut rng, 1.0, 16)).collect();
    let non_empty = candidates.iter().filter(|c| !c.is_empty()).count();
    assert!(non_empty > 50, "Demasiados candidatos vacíos: {}", 100 - non_empty);
}

#[test]
fn markov_respects_max_len() {
    use rand::SeedableRng;
    let chain = build_markov(3);
    let mut rng = rand::rngs::SmallRng::seed_from_u64(1);
    for max_len in [4, 8, 12, 16] {
        for _ in 0..50 {
            let c = chain.generate(&mut rng, 1.0, max_len);
            assert!(c.len() <= max_len, "Longitud {} excede max_len={}", c.len(), max_len);
        }
    }
}

#[test]
fn markov_seed_prefix() {
    use rand::SeedableRng;
    let chain = build_markov(3);
    let mut rng = rand::rngs::SmallRng::seed_from_u64(7);
    for _ in 0..20 {
        let c = chain.generate_with_seed("pass", &mut rng, 1.0, 12);
        assert!(c.starts_with("pass"), "Candidato '{}' sin prefijo 'pass'", c);
    }
}

// ─────────────────────────── Sampler ────────────────────────────────────────

#[test]
fn greedy_picks_argmax() {
    let logits = vec![0.1f32, 10.0, 0.5, 0.2];
    assert_eq!(SamplingStrategy::Greedy.sample(&logits, 1.0), 1);
}

#[test]
fn top_k_within_bounds() {
    let logits = vec![1.0f32; 95];
    let s = SamplingStrategy::TopK { k: 3 };
    for _ in 0..50 {
        assert!(s.sample(&logits, 1.0) < 3);
    }
}

// ─────────────────────────── Deduplicator ───────────────────────────────────

#[test]
fn dedup_rejects_seen() {
    let mut d = Deduplicator::new(1000, 0.001);
    assert!(d.is_new("abc"));
    assert!(!d.is_new("abc"));
}

#[test]
fn dedup_rate() {
    let mut d = Deduplicator::new(100, 0.001);
    for i in 0u64..50 { d.is_new(&format!("u{}", i)); }
    for i in 0u64..50 { d.is_new(&format!("u{}", i)); }
    assert!(d.duplicate_rate() >= 40.0);
}
