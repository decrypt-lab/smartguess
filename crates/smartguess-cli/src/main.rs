//! main.rs — Punto de entrada de SmartGuess CLI.

mod cli;

use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};
use tracing::{error, info};

use cli::{BenchArgs, Cli, Commands, EvaluateArgs, GenerateArgs, InfoArgs, TrainArgs};
use generator::output::CandidateWriter;
use shared::{GenerationConfig, ModelKind};

fn main() -> Result<()> {
    let cli = Cli::parse();

    // Inicializar logging (suprimido si --quiet)
    if !cli.quiet {
        tracing_subscriber::fmt()
            .with_env_filter(
                tracing_subscriber::EnvFilter::from_default_env()
                    .add_directive("smartguess=info".parse()?),
            )
            .init();
    }

    match cli.command {
        Commands::Generate(args) => cmd_generate(args, &cli.models_dir, cli.quiet),
        Commands::Train(args)    => cmd_train(args, &cli.models_dir),
        Commands::Evaluate(args) => cmd_evaluate(args, &cli.models_dir),
        Commands::Info(args)     => cmd_info(args, &cli.models_dir),
        Commands::Bench(args)    => cmd_bench(args, &cli.models_dir),
    }
}

// ─────────────────────────── generate ───────────────────────────────────────

fn cmd_generate(args: GenerateArgs, models_dir: &Path, quiet: bool) -> Result<()> {
    let cfg = GenerationConfig {
        model:       args.model,
        count:       args.count,
        temperature: args.temperature,
        sampling:    args.sampling,
        top_k:       args.top_k,
        min_len:     args.min_len,
        max_len:     args.max_len,
        seed:        args.seed,
        no_dedup:    args.no_dedup,
    };

    let writer = match &args.output {
        Some(path) => {
            if !quiet {
                info!("Salida → {}", path.display());
            }
            CandidateWriter::file(path)?
        }
        None => CandidateWriter::stdout(),
    };

    let pb = if !quiet {
        let bar = ProgressBar::new(args.count as u64);
        bar.set_style(
            ProgressStyle::with_template(
                "{spinner:.cyan} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({per_sec})",
            )?
            .progress_chars("=>-"),
        );
        Some(bar)
    } else {
        None
    };

    let start = Instant::now();

    let written = generator::run_generation(&cfg, models_dir, writer)?;

    if let Some(bar) = pb {
        bar.finish_with_message(format!("✓ {written} candidatos generados"));
    }

    if !quiet {
        let elapsed = start.elapsed();
        let throughput = written as f64 / elapsed.as_secs_f64();
        info!(
            "Completado: {} candidatos en {:.2}s ({:.0} cands/s)",
            written,
            elapsed.as_secs_f64(),
            throughput
        );
    }

    Ok(())
}

// ─────────────────────────── train ──────────────────────────────────────────

fn cmd_train(args: TrainArgs, models_dir: &Path) -> Result<()> {
    info!("Iniciando pipeline de entrenamiento…");
    info!("Dataset principal: {}", args.dataset.display());
    if let Some(custom) = &args.custom {
        info!("Dataset personalizado: {}", custom.display());
    }
    info!("Para entrenar ejecuta en Docker/WSL:");
    info!("  python -m training.preprocess --input {} --output data/processed", args.dataset.display());
    info!("  python -m training.train_markov --input data/processed/train.txt");
    info!("  python -m training.analyze_patterns --input data/processed/train.txt");
    if !args.no_lstm {
        info!("  python -m training.train_lstm");
        info!("  python -m training.export_onnx");
    }
    info!("O ejecuta: ./scripts/train_all.sh");
    Ok(())
}

// ──────────────────────────── evaluate ──────────────────────────────────────

fn cmd_evaluate(args: EvaluateArgs, models_dir: &Path) -> Result<()> {
    info!("Evaluación del modelo {:?}", args.model);
    info!("Test set: {}", args.test.display());
    info!("Para evaluar el LSTM ejecuta en Docker/WSL:");
    info!("  python -m training.evaluate --test {} {}", args.test.display(),
        if args.hit_rate { "--hit-rate" } else { "" });
    Ok(())
}

// ──────────────────────────── info ──────────────────────────────────────────

fn cmd_info(args: InfoArgs, models_dir: &Path) -> Result<()> {
    info!("Información del modelo: {:?}", args.model);

    match args.model {
        ModelKind::Markov => {
            let path = models_dir.join("markov_order3.bin");
            if path.exists() {
                let size = std::fs::metadata(&path)?.len();
                println!("Modelo Markov (orden 3)");
                println!("  Archivo: {}", path.display());
                println!("  Tamaño:  {:.1} MB", size as f64 / 1024.0 / 1024.0);
            } else {
                println!("⚠  Modelo Markov no encontrado: {}", path.display());
                println!("   Ejecuta: python -m training.train_markov");
            }
        }
        ModelKind::Lstm => {
            let path = models_dir.join("lstm_v1.onnx");
            if path.exists() {
                let size = std::fs::metadata(&path)?.len();
                println!("Modelo LSTM (ONNX)");
                println!("  Archivo: {}", path.display());
                println!("  Tamaño:  {:.1} MB", size as f64 / 1024.0 / 1024.0);
            } else {
                println!("⚠  Modelo LSTM no encontrado: {}", path.display());
                println!("   Ejecuta: python -m training.train_lstm && python -m training.export_onnx");
            }
        }
        ModelKind::Pattern => {
            let path = models_dir.join("patterns.json");
            if path.exists() {
                println!("Modelo de Patrones Estadísticos");
                println!("  Archivo: {}", path.display());
                let content = std::fs::read_to_string(&path)?;
                let json: serde_json::Value = serde_json::from_str(&content)?;
                if let Some(total) = json.get("total_passwords") {
                    println!("  Entrenado con: {} contraseñas", total);
                }
            } else {
                println!("⚠  patterns.json no encontrado: {}", path.display());
                println!("   Ejecuta: python -m training.analyze_patterns");
            }
        }
        ModelKind::Hybrid => {
            println!("Modo Híbrido: 50% Patrones + 30% Markov + 20% LSTM");
            println!("  Verifica que estén presentes:");
            println!("    {}", models_dir.join("patterns.json").display());
            println!("    {}", models_dir.join("markov_order3.bin").display());
            println!("    {} (opcional, cae a Markov si no existe)", models_dir.join("lstm_v1.onnx").display());
        }
    }

    Ok(())
}

// ──────────────────────────── bench ─────────────────────────────────────────

fn cmd_bench(args: BenchArgs, models_dir: &Path) -> Result<()> {
    info!("Benchmark: modelo={:?} count={}", args.model, args.count);

    let cfg = GenerationConfig {
        model:    args.model,
        count:    args.count,
        no_dedup: true,     // sin dedup para medir throughput real
        ..GenerationConfig::default()
    };

    let writer = CandidateWriter::null();   // descarta output para medir throughput puro
    let start  = Instant::now();

    let written = generator::run_generation(&cfg, models_dir, writer)?;

    let elapsed   = start.elapsed();
    let per_sec   = written as f64 / elapsed.as_secs_f64();

    println!("═══════════════════════════════════════════");
    println!("  Modelo:       {:?}", args.model);
    println!("  Candidatos:   {}", written);
    println!("  Tiempo:       {:.3}s", elapsed.as_secs_f64());
    println!("  Throughput:   {:.0} cands/s", per_sec);
    println!("  Throughput:   {:.2}M cands/s", per_sec / 1_000_000.0);
    println!("═══════════════════════════════════════════");

    Ok(())
}
