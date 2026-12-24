use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaInfo {
    pub path: String,
    pub size_bytes: u64,
    pub size_mb: f64,
    pub duration_s: f64,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub video_codec: String,
    pub pix_fmt: String,
    pub color_space: String,
    pub audio_codec: Option<String>,
    pub sample_rate: Option<u32>,
    pub channels: Option<u32>,
    pub bitrate_kbps: f64,
    pub has_faststart: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Span {
    pub start: f64,
    pub end: f64,
    pub duration: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoudnessInfo {
    pub integrated_lufs: Option<f64>,
    pub true_peak_dbtp: Option<f64>,
    pub lra_lu: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanResult {
    pub info: MediaInfo,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub md5: Option<String>,
    pub loudness: LoudnessInfo,
    pub black_spans: Vec<Span>,
    pub freeze_spans: Vec<Span>,
    pub silence_spans: Vec<Span>,
    pub dead_air_spans: Vec<Span>,
    pub scene_cuts: Vec<f64>,
    pub hidden_cut_candidates: Vec<f64>,
    pub elapsed_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckReport {
    pub ok: bool,
    pub profile: String,
    pub path: String,
    pub hard_fails: Vec<String>,
    pub warns: Vec<String>,
    pub metrics: CheckMetrics,
    pub elapsed_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckMetrics {
    pub duration_s: f64,
    pub size_mb: f64,
    pub resolution: String,
    pub fps: f64,
    pub pix_fmt: String,
    pub integrated_lufs: Option<f64>,
    pub true_peak_dbtp: Option<f64>,
    pub vo_ratio: Option<f64>,
    pub black_count: usize,
    pub freeze_count: usize,
    pub dead_air_count: usize,
    pub hidden_cut_count: usize,
    pub md5: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchCheckReport {
    pub ok: bool,
    pub profile: String,
    pub account: Option<String>,
    pub episode_count: usize,
    pub total_duration_s: f64,
    pub total_duration_min: f64,
    pub passed: usize,
    pub failed: usize,
    pub duplicate_md5_groups: Vec<Vec<String>>,
    pub album_fails: Vec<String>,
    pub album_warns: Vec<String>,
    pub items: Vec<CheckReport>,
    pub elapsed_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncodeReceipt {
    pub ok: bool,
    pub input: String,
    pub output: String,
    pub encoder: String,
    pub input_mb: f64,
    pub output_mb: f64,
    pub duration_s: f64,
    pub elapsed_s: f64,
    pub speed_x: f64,
    pub target_lufs: Option<f64>,
    pub max_mb: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TailTagReceipt {
    pub ok: bool,
    pub tag_text: String,
    pub account: String,
    pub skipped_main_account: bool,
    pub encoder: String,
    pub processed: usize,
    pub skipped_existing: usize,
    pub failed: usize,
    pub total_output_mb: f64,
    pub elapsed_s: f64,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DedupVariant {
    pub variant: String,
    pub path: String,
    pub size_mb: f64,
    pub md5: String,
    pub elapsed_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DedupReceipt {
    pub ok: bool,
    pub input: String,
    pub encoder: String,
    pub all_unique_md5: bool,
    pub variants: Vec<DedupVariant>,
    pub elapsed_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchResult {
    pub input: String,
    pub duration_s: f64,
    pub scan_elapsed_s: f64,
    pub nvenc_available: bool,
    pub nvenc_elapsed_s: Option<f64>,
    pub nvenc_speed_x: Option<f64>,
    pub nvenc_size_mb: Option<f64>,
    pub x264_elapsed_s: f64,
    pub x264_speed_x: f64,
    pub x264_size_mb: f64,
    pub speedup_vs_x264: Option<f64>,
}
