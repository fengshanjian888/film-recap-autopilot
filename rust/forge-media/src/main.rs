mod ff;
mod ops;
mod recap;
mod rules;
mod types;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "forge-media",
    version,
    about = "Fast Rust CLI for multi-platform video recap QA, parallel tail-tagging, NVENC encoding, dedup variants, and contact sheets"
)]
struct Cli {
    /// Pretty-print JSON output (omit for minimal LLM-token footprint)
    #[arg(long, global = true)]
    pretty: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Single-pass media probe + black/freeze/silence/dead-air/loudness/scdet/hcut scan
    Scan {
        input: PathBuf,
        #[arg(long)]
        md5: bool,
        #[arg(long, default_value_t = 12.0)]
        scdet_threshold: f64,
    },

    /// Unified physical QA + production rules gate (single file or directory batch)
    Check {
        target: PathBuf,
        /// Profile: recap-v5 | long-v2 | pure-clip | upload
        #[arg(long, default_value = "recap-v5")]
        profile: String,
        #[arg(long)]
        account: Option<String>,
        #[arg(long)]
        main_account: Option<String>,
        #[arg(long)]
        tail_tagged: bool,
        #[arg(long)]
        new_album: bool,
        #[arg(long)]
        manifest: Option<PathBuf>,
        #[arg(long, default_value_t = 4)]
        workers: usize,
    },

    /// Parallel batch 2.5s bottom-right customizable tail-tagger
    TailTag {
        input: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        /// Tail-tag label text (e.g. your channel mark)
        #[arg(long, default_value = "CHANNEL")]
        text: String,
        #[arg(long, default_value = "default")]
        account: String,
        /// Optional primary account name to auto-skip tagging
        #[arg(long)]
        skip_account: Option<String>,
        #[arg(long, default_value_t = 3)]
        workers: usize,
        #[arg(long)]
        force_main: bool,
        #[arg(long)]
        skip_existing: bool,
        #[arg(long)]
        cpu: bool,
    },

    /// Generate 3 clean dedup variants (01_original, 02_sharp, 03_pip1) with unique MD5s
    Dedup {
        input: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        max_mb: Option<f64>,
        #[arg(long)]
        cpu: bool,
    },

    /// Smart RTX NVENC encoder with automatic <max_mb bitrate sizing and optional two-pass loudnorm
    Encode {
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        max_mb: Option<f64>,
        #[arg(long, allow_hyphen_values = true)]
        loudnorm: Option<f64>,
        #[arg(long, default_value_t = -1.5, allow_hyphen_values = true)]
        true_peak: f64,
        #[arg(long, default_value_t = 22)]
        cq: u32,
        #[arg(long)]
        hevc: bool,
        #[arg(long)]
        cpu: bool,
    },

    /// Fast parallel contact-sheet generator stitched purely in Rust
    Sheet {
        video: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 4)]
        cols: u32,
        #[arg(long, default_value_t = 4)]
        rows: u32,
        #[arg(long, default_value_t = 360)]
        tile_w: u32,
    },

    /// Validate .env file with multiline-quote awareness
    CheckEnv {
        path: PathBuf,
    },

    /// Slice SRT/JSON transcript into compact token-lean numbered evidence lines
    Evidence {
        path: PathBuf,
        #[arg(long)]
        window: Option<String>,
        #[arg(long, default_value_t = 12.0)]
        pad_s: f64,
        #[arg(long, default_value_t = 60)]
        max_lines: usize,
    },

    /// Pre-render narration script & retention gate (VO ratio >= 70%, hook, duplicates, clichés)
    VoLint {
        path: PathBuf,
        #[arg(long)]
        target_dur: Option<f64>,
        #[arg(long, default_value_t = 4.6)]
        cps: f64,
    },

    /// Validate SRT/JSON subtitles (overlaps, line length, reading speed)
    SubCheck {
        path: PathBuf,
        #[arg(long, default_value_t = 18)]
        max_chars: usize,
        #[arg(long, default_value_t = 8.5)]
        max_cps: f64,
    },

    /// Check hardware NVENC capability and benchmark scan + NVENC vs libx264
    Bench {
        input: PathBuf,
    },
}

fn print_json<T: serde::Serialize>(val: &T, pretty: bool) -> Result<()> {
    let s = if pretty {
        serde_json::to_string_pretty(val)?
    } else {
        serde_json::to_string(val)?
    };
    println!("{s}");
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Scan {
            input,
            md5,
            scdet_threshold,
        } => {
            let res = ff::scan_media(&input, md5, scdet_threshold)?;
            print_json(&res, cli.pretty)?;
        }
        Commands::Check {
            target,
            profile,
            account,
            main_account,
            tail_tagged,
            new_album,
            manifest,
            workers,
        } => {
            let prof = rules::Profile::parse(&profile)?;
            if target.is_dir() {
                let res = rules::check_batch(
                    &target,
                    prof,
                    account.as_deref(),
                    main_account.as_deref(),
                    tail_tagged,
                    new_album,
                    workers,
                )?;
                print_json(&res, cli.pretty)?;
                if !res.ok {
                    std::process::exit(1);
                }
            } else {
                let res = rules::check_single(
                    &target,
                    prof,
                    account.as_deref(),
                    main_account.as_deref(),
                    tail_tagged,
                    manifest.as_deref(),
                )?;
                print_json(&res, cli.pretty)?;
                if !res.ok {
                    std::process::exit(1);
                }
            }
        }
        Commands::TailTag {
            input,
            out_dir,
            text,
            account,
            skip_account,
            workers,
            force_main,
            skip_existing,
            cpu,
        } => {
            let res = ops::tail_tag_batch(
                &input,
                &out_dir,
                &text,
                &account,
                skip_account.as_deref(),
                workers,
                force_main,
                skip_existing,
                cpu,
            )?;
            print_json(&res, cli.pretty)?;
            if !res.ok {
                std::process::exit(1);
            }
        }
        Commands::Dedup {
            input,
            out_dir,
            max_mb,
            cpu,
        } => {
            let res = ops::dedup_three(&input, &out_dir, max_mb, cpu)?;
            print_json(&res, cli.pretty)?;
            if !res.ok {
                std::process::exit(1);
            }
        }
        Commands::Encode {
            input,
            out,
            max_mb,
            loudnorm,
            true_peak,
            cq,
            hevc,
            cpu,
        } => {
            let res = ops::encode_smart(
                &input,
                &out,
                max_mb,
                loudnorm,
                true_peak,
                cq,
                hevc,
                cpu,
            )?;
            print_json(&res, cli.pretty)?;
        }
        Commands::Sheet {
            video,
            out,
            cols,
            rows,
            tile_w,
        } => {
            let res = ops::build_contact_sheet(&video, &out, cols, rows, tile_w)?;
            print_json(&res, cli.pretty)?;
        }
        Commands::CheckEnv { path } => {
            let res = rules::validate_env_file(&path)?;
            print_json(&res, cli.pretty)?;
        }
        Commands::Evidence {
            path,
            window,
            pad_s,
            max_lines,
        } => {
            let res = recap::slice_evidence(&path, window.as_deref(), pad_s, max_lines)?;
            print_json(&res, cli.pretty)?;
        }
        Commands::VoLint {
            path,
            target_dur,
            cps,
        } => {
            let res = recap::lint_vo(&path, target_dur, cps)?;
            print_json(&res, cli.pretty)?;
            if !res.ok {
                std::process::exit(1);
            }
        }
        Commands::SubCheck {
            path,
            max_chars,
            max_cps,
        } => {
            let res = recap::check_subtitles(&path, max_chars, max_cps)?;
            print_json(&res, cli.pretty)?;
            if !res.ok {
                std::process::exit(1);
            }
        }
        Commands::Bench { input } => {
            let res = ops::run_bench(&input)?;
            print_json(&res, cli.pretty)?;
        }
    }
    Ok(())
}
