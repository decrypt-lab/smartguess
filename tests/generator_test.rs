//! tests/generator_test.rs — Tests de integración para el motor de generación.

use std::io::BufRead;
use std::path::Path;

use generator::markov::MarkovChain;
use generator::sampler::SamplingStrategy;
use rand::SeedableRng;
use rand::rngs::SmallRng;

const FIXTURES: &str = "tests/fixtures/mini_rockyou.txt";

// ─────────────────────────── Markov ─────────────────────────────────────────

fn build_markov_from_fixture(order: usize) -> MarkovChain {
    let passwords: Vec<String> = std::io::BufReader::new(
        std::fs::File::open(FIXTURES).expect("mini_rockyou.txt no encontrado")
    )
    .lines()
    .filter_map(|l| l.ok())
    .filter(|l| !l.is_empty())
    .collect();

    MarkovChain::build_from_iter(passwords.into_iter(), order)
}

#[test]
fn markov_order3_generates_candidates() {
    let chain = build_markov_from_fixture(3);
    let mut rng = SmallRng::seed_from_u64(42);

    let candidates: Vec<String> = (0..100)
        .map(|_| chain.generate(&mut rng, 1.0, 16))
        .collect();

    assert!(!candidates.is_empty());
    let non_empty = candidates.iter().filter(|c| !c.is_empty()).count();
    assert!(non_empty > 50, "Demasiados candidatos vacíos: {}", 100 - non_empty);
}

#[test]
fn markov_respects_max_len() {
    let chain = build_markov_from_fixture(3);
    let mut rng = SmallRng::seed_from_u64(1);

    for max_len in [4, 8, 12, 16] {
        for _ in 0..50 {
            let c = chain.generate(&mut rng, 1.0, max_len);
            assert!(
                c.len() <= max_len,
                "Longitud {} excede max_len={}: '{}'",
                c.len(), max_len, c
            );
        }
    }
}

#[test]
fn markov_with_seed_starts_with_prefix() {
    let chain = build_markov_from_fixture(3);
    let mut rng = SmallRng::seed_from_u64(7);

    for _ in 0..20 {
        let c = chain.generate_with_seed("pass", &mut rng, 1.0, 12);
        assert!(
            c.starts_with("pass"),
            "Candidato '{}' no comienza con 'pass'",
            c
        );
    }
}

#[test]
fn markov_temperature_affects_diversity() {
    let chain = build_markov_from_fixture(3);
    let mut rng_low  = SmallRng::seed_from_u64(99);
    let mut rng_high = SmallRng::seed_from_u64(99);

    let low_temp:  Vec<String> = (0..200).map(|_| chain.generate(&mut rng_low,  0.3, 12)).collect();
    let high_temp: Vec<String> = (0..200).map(|_| chain.generate(&mut rng_high, 2.0, 12)).collect();

    let unique_low:  std::collections::HashSet<_> = low_temp.iter().collect();
    let unique_high: std::collections::HashSet<_> = high_temp.iter().collect();

    // Temperatura alta debería producir más diversidad
    assert!(
        unique_high.len() >= unique_low.len(),
        "Alta temperatura debería producir ≥ diversidad que baja: high={} low={}",
        unique_high.len(), unique_low.len()
    );
}

// ──────────────────────────── Sampler ───────────────────────────────────────

#[test]
fn sampler_greedy_deterministic() {
    let logits = vec![0.1f32, 10.0f32, 0.5f32, 0.2f32];
    let s = SamplingStrategy::Greedy;
    // Siempre debe devolver el índice 1 (máximo)
    for _ in 0..10 {
        assert_eq!(s.sample(&logits, 1.0), 1);
    }
}

#[test]
fn sampler_topk_within_k() {
    // Con todos logits iguales, top-k=3 debe seleccionar entre [0,1,2]
    let logits = vec![1.0f32; 10];
    let s = SamplingStrategy::TopK { k: 3 };
    for _ in 0..50 {
        let idx = s.sample(&logits, 1.0);
        assert!(idx < 3, "TopK(3) devolvió índice {} fuera del rango [0,3)", idx);
    }
}

#[test]
fn sampler_nucleus_valid_index() {
    let logits: Vec<f32> = (0..95).map(|i| i as f32 * 0.1).collect();
    let s = SamplingStrategy::Nucleus { p: 0.9 };
    for _ in 0..50 {
        let idx = s.sample(&logits, 1.0);
        assert!(idx < 95, "Nucleus devolvió índice {} fuera del vocabulario", idx);
    }
}

// ──────────────────────────── Deduplicator ──────────────────────────────────

#[test]
fn deduplicator_rejects_seen_items() {
    use generator::deduplicator::Deduplicator;

    let mut d = Deduplicator::new(10_000, 0.001);
    let passwords = ["password", "qwerty", "123456", "iloveyou"];

    // Primera pasada: todos son nuevos
    for pw in &passwords {
        assert!(d.is_new(pw), "'{}' debería ser nuevo", pw);
    }

    // Segunda pasada: todos son duplicados
    for pw in &passwords {
        assert!(!d.is_new(pw), "'{}' debería ser duplicado", pw);
    }
}

#[test]
fn deduplicator_duplicate_rate_calculation() {
    use generator::deduplicator::Deduplicator;

    let mut d = Deduplicator::new(100, 0.001);
    for i in 0u64..50 {
        let s = format!("unique_{}", i);
        d.is_new(&s);
    }
    for i in 0u64..50 {
        let s = format!("unique_{}", i);
        d.is_new(&s);  // duplicados
    }

    let rate = d.duplicate_rate();
    assert!(rate >= 40.0, "Tasa de duplicados esperada ≥ 40%, obtenido: {:.1}%", rate);
}
