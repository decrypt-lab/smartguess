//! deduplicator.rs — Bloom filter para evitar candidatos duplicados.
//!
//! Usar un HashSet para 100M+ contraseñas consumiría varios GB de RAM.
//! El Bloom filter ocupa ~120MB para 100M items con FP rate del 0.1%.

use bloomfilter::Bloom;

/// Wrapper sobre un Bloom filter probabilístico.
pub struct Deduplicator {
    filter: Bloom<str>,
    /// Tasa de falsos positivos configurada (informativa).
    pub false_positive_rate: f64,
    /// Total de llamadas a `is_new`.
    pub total_checks: u64,
    /// Total de candidatos marcados como nuevos.
    pub unique_count: u64,
}

impl Deduplicator {
    /// Crea un nuevo deduplicador.
    ///
    /// # Args
    /// - `expected_items`:     Número estimado de candidatos únicos
    /// - `false_positive_rate`: Tasa de FP aceptable (0.001 = 0.1%)
    pub fn new(expected_items: usize, false_positive_rate: f64) -> Self {
        // bitmap_size en bits: calculado por la librería bloom según items y fp_rate
        let filter = Bloom::new_for_fp_rate(expected_items, false_positive_rate);
        Deduplicator {
            filter,
            false_positive_rate,
            total_checks: 0,
            unique_count: 0,
        }
    }

    /// Retorna `true` si el candidato es nuevo (no visto antes); `false` si probablemente
    /// ya fue generado. Un `false` positivo hace que un candidato válido sea ignorado
    /// con la probabilidad `false_positive_rate`.
    pub fn is_new(&mut self, candidate: &str) -> bool {
        self.total_checks += 1;
        if self.filter.check(candidate) {
            // Probable duplicado
            false
        } else {
            self.filter.set(candidate);
            self.unique_count += 1;
            true
        }
    }

    /// Porcentaje de duplicados detectados.
    pub fn duplicate_rate(&self) -> f64 {
        if self.total_checks == 0 {
            return 0.0;
        }
        let dups = self.total_checks - self.unique_count;
        dups as f64 / self.total_checks as f64 * 100.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_items_pass() {
        let mut d = Deduplicator::new(1000, 0.001);
        assert!(d.is_new("password123"));
        assert!(d.is_new("qwerty"));
    }

    #[test]
    fn duplicate_is_rejected() {
        let mut d = Deduplicator::new(1000, 0.001);
        assert!(d.is_new("duplicate"));
        assert!(!d.is_new("duplicate"));
    }
}
