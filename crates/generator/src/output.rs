//! output.rs — Escritura buffereada de candidatos a stdout o archivo.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use anyhow::Result;

/// Destino de escritura de candidatos.
enum Sink {
    Stdout(BufWriter<io::Stdout>),
    File(BufWriter<File>),
    /// Descartar toda la salida (usado para benchmarks de throughput puro).
    Null,
}

/// Escritor buffereado de candidatos. Compatible con stdout y archivos.
///
/// El buffer de 64KB reduce las llamadas al sistema manteniendo la latencia baja
/// cuando se usa en pipe con otros programas (hashcat, fastarchivecrack).
pub struct CandidateWriter {
    sink:    Sink,
    written: u64,
}

impl CandidateWriter {
    /// Crea un escritor apuntando a stdout.
    pub fn stdout() -> Self {
        CandidateWriter {
            sink:    Sink::Stdout(BufWriter::with_capacity(64 * 1024, io::stdout())),
            written: 0,
        }
    }

    /// Crea un escritor que descarta toda la salida (benchmarks de throughput puro).
    pub fn null() -> Self {
        CandidateWriter { sink: Sink::Null, written: 0 }
    }

    /// Crea un escritor apuntando a un archivo.
    pub fn file(path: &Path) -> Result<Self> {
        let file = File::create(path)?;
        Ok(CandidateWriter {
            sink:    Sink::File(BufWriter::with_capacity(64 * 1024, file)),
            written: 0,
        })
    }

    /// Escribe un candidato seguido de newline.
    #[inline]
    pub fn write(&mut self, candidate: &str) -> Result<()> {
        match &mut self.sink {
            Sink::Stdout(w) => writeln!(w, "{}", candidate)?,
            Sink::File(w)   => writeln!(w, "{}", candidate)?,
            Sink::Null      => {}
        }
        self.written += 1;
        Ok(())
    }

    /// Vacía el buffer al destino final.
    pub fn flush(&mut self) -> Result<()> {
        match &mut self.sink {
            Sink::Stdout(w) => w.flush()?,
            Sink::File(w)   => w.flush()?,
            Sink::Null      => {}
        }
        Ok(())
    }

    /// Número de candidatos escritos.
    pub fn written(&self) -> u64 {
        self.written
    }
}
