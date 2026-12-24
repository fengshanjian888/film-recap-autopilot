use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::thread;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use md5::{Digest as Md5Digest, Md5};
use regex::Regex;
use serde_json::Value;

use crate::types::{LoudnessInfo, MediaInfo, ScanResult, Span};

static NVENC_H264_OK: OnceLock<bool> = OnceLock::new();
static NVENC_HEVC_OK: OnceLock<bool> = OnceLock::new();

pub fn round2(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 100.0).round() / 100.0
}

pub fn round3(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 1000.0).round() / 1000.0
}

/// Fast pure-Rust MP4 box scan to verify `moov` appears before `mdat` (+faststart).
pub fn check_faststart(path: &Path) -> Option<bool> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    if ext != "mp4" && ext != "mov" && ext != "m4v" {
        return None;
    }
    let mut f = File::open(path).ok()?;
    let file_len = f.metadata().ok()?.len();
    let mut pos: u64 = 0;
    let mut header = [0u8; 16];
    for _ in 0..64 {
        if file_len.saturating_sub(pos) < 8 {
            break;
        }
        f.seek(SeekFrom::Start(pos)).ok()?;
        let n = f.read(&mut header[..8]).ok()?;
        if n < 8 {
            break;
        }
        let sz32 = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as u64;
        let box_type = &header[4..8];
        if box_type == b"moov" {
            return Some(true);
        }
        if box_type == b"mdat" {
            return Some(false);
        }
        let box_size = if sz32 == 1 {
            if file_len.saturating_sub(pos) < 16 {
                break;
            }
            let n2 = f.read(&mut header[8..16]).ok()?;
            if n2 < 8 {
                break;
            }
            u64::from_be_bytes([
                header[8], header[9], header[10], header[11], header[12], header[13], header[14],
                header[15],
            ])
        } else if sz32 == 0 {
            break;
        } else {
            sz32
        };
        if box_size < 8 {
            break;
        }
        pos = pos.saturating_add(box_size);
    }
    None
}

pub fn file_md5(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("open for md5: {}", path.display()))?;
    let mut hasher = Md5::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

pub fn parse_fps_str(s: &str) -> f64 {
    if let Some((a, b)) = s.split_once('/') {
        let num: f64 = a.trim().parse().unwrap_or(0.0);
        let den: f64 = b.trim().parse().unwrap_or(1.0);
        if num.is_finite() && den.is_finite() && num >= 0.0 && den > 0.0 {
            return round3(num / den);
        }
        return 0.0;
    }
    let v = s.trim().parse::<f64>().unwrap_or(0.0);
    if v.is_finite() && v >= 0.0 {
        round3(v)
    } else {
        0.0
    }
}

pub fn probe_media(path: &Path) -> Result<MediaInfo> {
    if !path.is_file() {
        bail!("media file not found: {}", path.display());
    }
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(path)
        .output()
        .context("failed to execute ffprobe")?;
    if !out.status.success() {
        bail!(
            "ffprobe failed on {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let v: Value = serde_json::from_slice(&out.stdout).context("parse ffprobe json")?;
    let format = v.get("format").cloned().unwrap_or(Value::Null);
    let streams = v
        .get("streams")
        .and_then(|s| s.as_array())
        .cloned()
        .unwrap_or_default();

    let vstream = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(|x| x.as_str()) == Some("video"));
    let astream = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(|x| x.as_str()) == Some("audio"));

    let meta = std::fs::metadata(path)?;
    let size_bytes = meta.len();
    let duration_s = format
        .get("duration")
        .and_then(|x| x.as_str())
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|d| d.is_finite() && *d >= 0.0)
        .unwrap_or(0.0);
    let bitrate_kbps = format
        .get("bit_rate")
        .and_then(|x| x.as_str())
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|b| b.is_finite() && *b >= 0.0)
        .map(|b| round2(b / 1000.0))
        .unwrap_or_else(|| {
            if duration_s > 0.0 {
                round2((size_bytes as f64 * 8.0) / duration_s / 1000.0)
            } else {
                0.0
            }
        });

    let (width, height, fps, video_codec, pix_fmt, color_space) = if let Some(vs) = vstream {
        let fps_s = vs
            .get("avg_frame_rate")
            .and_then(|x| x.as_str())
            .filter(|s| *s != "0/0")
            .or_else(|| vs.get("r_frame_rate").and_then(|x| x.as_str()))
            .unwrap_or("0/1");
        (
            vs.get("width").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
            vs.get("height").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
            parse_fps_str(fps_s),
            vs.get("codec_name")
                .and_then(|x| x.as_str())
                .unwrap_or("unknown")
                .to_string(),
            vs.get("pix_fmt")
                .and_then(|x| x.as_str())
                .unwrap_or("unknown")
                .to_string(),
            vs.get("color_space")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
        )
    } else {
        (0, 0, 0.0, "none".to_string(), "none".to_string(), String::new())
    };

    let (audio_codec, sample_rate, channels) = if let Some(as_) = astream {
        (
            as_.get("codec_name")
                .and_then(|x| x.as_str())
                .map(|s| s.to_string()),
            as_.get("sample_rate")
                .and_then(|x| x.as_str())
                .and_then(|s| s.parse::<u32>().ok()),
            as_.get("channels").and_then(|x| x.as_u64()).map(|c| c as u32),
        )
    } else {
        (None, None, None)
    };

    Ok(MediaInfo {
        path: path.to_string_lossy().to_string(),
        size_bytes,
        size_mb: round2(size_bytes as f64 / (1024.0 * 1024.0)),
        duration_s: round3(duration_s),
        width,
        height,
        fps,
        video_codec,
        pix_fmt,
        color_space,
        audio_codec,
        sample_rate,
        channels,
        bitrate_kbps,
        has_faststart: check_faststart(path),
    })
}

fn probe_nvenc_encoder(encoder: &str) -> bool {
    let status = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=256x256:d=0.1:r=30",
            "-frames:v",
            "2",
            "-c:v",
            encoder,
            "-f",
            "null",
            "-",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    matches!(status, Ok(s) if s.success())
}

pub fn has_h264_nvenc() -> bool {
    *NVENC_H264_OK.get_or_init(|| probe_nvenc_encoder("h264_nvenc"))
}

pub fn has_hevc_nvenc() -> bool {
    *NVENC_HEVC_OK.get_or_init(|| probe_nvenc_encoder("hevc_nvenc"))
}

pub fn find_windows_font(prefer_bold_cjk: bool) -> Option<PathBuf> {
    let candidates: &[&str] = if prefer_bold_cjk {
        &[
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ]
    } else {
        &[
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\msyh.ttc",
        ]
    };
    candidates.iter().map(PathBuf::from).find(|p| p.is_file())
}

pub fn escape_ffmpeg_filter_path(path: &Path) -> String {
    let s = path.to_string_lossy().replace('\\', "/");
    s.replace(':', "\\:").replace('\'', "\\'")
}

fn parse_black_spans(stderr: &str) -> Vec<Span> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(
            r"black_start:(\d+(?:\.\d+)?)\s+black_end:(\d+(?:\.\d+)?)\s+black_duration:(\d+(?:\.\d+)?)",
        )
        .unwrap()
    });
    re.captures_iter(stderr)
        .filter_map(|c| {
            let start = c[1].parse::<f64>().ok()?;
            let end = c[2].parse::<f64>().ok()?;
            let duration = c[3].parse::<f64>().ok()?;
            if !start.is_finite() || !end.is_finite() || !duration.is_finite() || end < start {
                return None;
            }
            Some(Span {
                start: round3(start),
                end: round3(end),
                duration: round3(duration.max(0.0)),
            })
        })
        .collect()
}

fn parse_freeze_spans(stderr: &str) -> Vec<Span> {
    static RE_START: OnceLock<Regex> = OnceLock::new();
    static RE_DUR: OnceLock<Regex> = OnceLock::new();
    let re_start = RE_START.get_or_init(|| Regex::new(r"freeze_start:\s*(\d+(?:\.\d+)?)").unwrap());
    let re_dur = RE_DUR.get_or_init(|| Regex::new(r"freeze_duration:\s*(\d+(?:\.\d+)?)").unwrap());
    let mut out = Vec::new();
    let mut cur_start: Option<f64> = None;
    for line in stderr.lines() {
        if let Some(c) = re_start.captures(line) {
            cur_start = c[1].parse::<f64>().ok().filter(|v| v.is_finite());
        }
        if let Some(c) = re_dur.captures(line)
            && let (Some(st), Ok(dur)) = (cur_start.take(), c[1].parse::<f64>())
            && dur.is_finite()
            && dur >= 0.0
        {
            out.push(Span {
                start: round3(st),
                end: round3(st + dur),
                duration: round3(dur),
            });
        }
    }
    out
}

fn parse_silence_spans(stderr: &str, total_dur: f64) -> Vec<Span> {
    static RE_START: OnceLock<Regex> = OnceLock::new();
    static RE_END: OnceLock<Regex> = OnceLock::new();
    let re_start = RE_START.get_or_init(|| Regex::new(r"silence_start:\s*(-?\d+(?:\.\d+)?)").unwrap());
    let re_end = RE_END.get_or_init(|| {
        Regex::new(r"silence_end:\s*(\d+(?:\.\d+)?)\s*\|\s*silence_duration:\s*(\d+(?:\.\d+)?)")
            .unwrap()
    });
    let mut out = Vec::new();
    let mut cur_start: Option<f64> = None;
    for line in stderr.lines() {
        if let Some(c) = re_start.captures(line) {
            cur_start = c[1]
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .map(|v| v.max(0.0));
        }
        if let Some(c) = re_end.captures(line)
            && let (Ok(end), Ok(dur)) = (c[1].parse::<f64>(), c[2].parse::<f64>())
            && end.is_finite()
            && dur.is_finite()
            && dur >= 0.0
        {
            let st = cur_start.take().unwrap_or((end - dur).max(0.0));
            out.push(Span {
                start: round3(st),
                end: round3(end),
                duration: round3(dur),
            });
        }
    }
    if let Some(st) = cur_start
        && total_dur.is_finite()
        && total_dur > st
    {
        out.push(Span {
            start: round3(st),
            end: round3(total_dur),
            duration: round3(total_dur - st),
        });
    }
    out
}

fn parse_scdet_times(stderr: &str) -> Vec<f64> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"lavfi\.scd\.time:\s*(\d+(?:\.\d+)?)").unwrap());
    re.captures_iter(stderr)
        .filter_map(|c| c[1].parse::<f64>().ok().filter(|v| v.is_finite()).map(round3))
        .collect()
}

fn parse_ebur128_summary(stderr: &str) -> LoudnessInfo {
    static RE_I: OnceLock<Regex> = OnceLock::new();
    static RE_LRA: OnceLock<Regex> = OnceLock::new();
    static RE_TP: OnceLock<Regex> = OnceLock::new();
    let re_i = RE_I.get_or_init(|| Regex::new(r"(?m)^\s*I:\s*(-?\d+(?:\.\d+)?)\s*LUFS").unwrap());
    let re_lra = RE_LRA.get_or_init(|| Regex::new(r"(?m)^\s*LRA:\s*(\d+(?:\.\d+)?)\s*LU").unwrap());
    let re_tp = RE_TP.get_or_init(|| Regex::new(r"(?m)^\s*Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS").unwrap());
    let integrated_lufs = re_i
        .captures_iter(stderr)
        .last()
        .and_then(|c| c[1].parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .map(round2);
    let lra_lu = re_lra
        .captures_iter(stderr)
        .last()
        .and_then(|c| c[1].parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .map(round2);
    let true_peak_dbtp = re_tp
        .captures_iter(stderr)
        .last()
        .and_then(|c| c[1].parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .map(round2);
    LoudnessInfo {
        integrated_lufs,
        true_peak_dbtp,
        lra_lu,
    }
}

/// Find cuts that happen within a short interval (possible flash/hidden-cut artifacts `hcuts`).
pub fn find_hidden_cut_candidates(cuts: &[f64], max_gap_s: f64) -> Vec<f64> {
    if !max_gap_s.is_finite() || max_gap_s <= 0.0 {
        return Vec::new();
    }
    let mut hcuts = Vec::new();
    for w in cuts.windows(2) {
        if w[0].is_finite() && w[1].is_finite() && w[1] - w[0] > 0.0 && w[1] - w[0] < max_gap_s {
            hcuts.push(w[1]);
        }
    }
    hcuts
}

/// Single-pass visual analysis + parallel audio analysis (+ optional MD5) for maximum speed.
pub fn scan_media(path: &Path, include_md5: bool, scdet_threshold: f64) -> Result<ScanResult> {
    let t0 = Instant::now();
    let info = probe_media(path)?;
    let has_video = info.width > 0 && info.height > 0;
    let has_audio = info.audio_codec.is_some();
    let dur = info.duration_s;

    let (visual_res, audio_res, md5_res) = thread::scope(|s| {
        let v_handle = if has_video {
            Some(s.spawn(|| -> Result<String> {
                let vf = format!(
                    "blackdetect=d=0.5:pix_th=0.10,freezedetect=n=-60dB:d=2.0,scdet=threshold={scdet_threshold:.1}"
                );
                let out = Command::new("ffmpeg")
                    .args(["-hide_banner", "-nostats", "-i"])
                    .arg(path)
                    .args(["-an", "-vf", &vf, "-f", "null", "-"])
                    .output()
                    .context("ffmpeg visual scan failed")?;
                if !out.status.success() {
                    bail!(
                        "ffmpeg visual scan failed on {}: {}",
                        path.display(),
                        String::from_utf8_lossy(&out.stderr).trim()
                    );
                }
                Ok(String::from_utf8_lossy(&out.stderr).to_string())
            }))
        } else {
            None
        };

        let a_handle = if has_audio {
            Some(s.spawn(|| -> Result<(String, String)> {
                // Run silence + ebur128 in one single audio decode pass!
                let af = "silencedetect=noise=-55dB:d=2.5,ebur128=peak=true:framelog=quiet";
                let out = Command::new("ffmpeg")
                    .args(["-hide_banner", "-nostats", "-i"])
                    .arg(path)
                    .args(["-vn", "-af", af, "-f", "null", "-"])
                    .output()
                    .context("ffmpeg audio scan failed")?;
                if !out.status.success() {
                    bail!(
                        "ffmpeg audio scan failed on {}: {}",
                        path.display(),
                        String::from_utf8_lossy(&out.stderr).trim()
                    );
                }
                let main_err = String::from_utf8_lossy(&out.stderr).to_string();

                // Second fast check for extreme dead-air (-85dB, catches -91dB CTA silent tails >= 0.8s)
                let out_da = Command::new("ffmpeg")
                    .args(["-hide_banner", "-nostats", "-i"])
                    .arg(path)
                    .args(["-vn", "-af", "silencedetect=noise=-85dB:d=0.8", "-f", "null", "-"])
                    .output()
                    .context("ffmpeg dead-air scan failed")?;
                if !out_da.status.success() {
                    bail!(
                        "ffmpeg dead-air scan failed on {}: {}",
                        path.display(),
                        String::from_utf8_lossy(&out_da.stderr).trim()
                    );
                }
                let da_err = String::from_utf8_lossy(&out_da.stderr).to_string();
                Ok((main_err, da_err))
            }))
        } else {
            None
        };

        let m_handle = if include_md5 {
            Some(s.spawn(|| file_md5(path)))
        } else {
            None
        };

        let v = v_handle.map(|h| h.join().unwrap());
        let a = a_handle.map(|h| h.join().unwrap());
        let m = m_handle.map(|h| h.join().unwrap());
        (v, a, m)
    });

    let (black_spans, freeze_spans, scene_cuts) = match visual_res {
        Some(Ok(err)) => (
            parse_black_spans(&err),
            parse_freeze_spans(&err),
            parse_scdet_times(&err),
        ),
        Some(Err(e)) => return Err(e),
        None => (vec![], vec![], vec![]),
    };

    let (loudness, silence_spans, dead_air_spans) = match audio_res {
        Some(Ok((err, da_err))) => (
            parse_ebur128_summary(&err),
            parse_silence_spans(&err, dur),
            parse_silence_spans(&da_err, dur),
        ),
        Some(Err(e)) => return Err(e),
        None => (
            LoudnessInfo {
                integrated_lufs: None,
                true_peak_dbtp: None,
                lra_lu: None,
            },
            vec![],
            vec![],
        ),
    };

    let md5 = match md5_res {
        Some(Ok(h)) => Some(h),
        Some(Err(e)) => return Err(e),
        None => None,
    };

    let hidden_cut_candidates = find_hidden_cut_candidates(&scene_cuts, 0.65);

    Ok(ScanResult {
        info,
        md5,
        loudness,
        black_spans,
        freeze_spans,
        silence_spans,
        dead_air_spans,
        scene_cuts,
        hidden_cut_candidates,
        elapsed_s: round2(t0.elapsed().as_secs_f64()),
    })
}

#[derive(Debug, Clone)]
pub struct LoudnormMeasured {
    pub input_i: String,
    pub input_tp: String,
    pub input_lra: String,
    pub input_thresh: String,
    pub target_offset: String,
}

pub fn measure_loudnorm_json(path: &Path, target_lufs: f64, target_tp: f64) -> Result<LoudnormMeasured> {
    if !target_lufs.is_finite() || !target_tp.is_finite() {
        bail!("loudnorm target values must be finite");
    }
    let af = format!("loudnorm=I={target_lufs:.1}:TP={target_tp:.1}:LRA=11:print_format=json");
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-nostats", "-i"])
        .arg(path)
        .args(["-vn", "-af", &af, "-f", "null", "-"])
        .output()
        .context("ffmpeg loudnorm measure failed")?;
    let err = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        bail!("ffmpeg loudnorm measure failed on {}: {}", path.display(), err.trim());
    }
    let start = err.rfind('{').context("loudnorm JSON missing start brace")?;
    let end = err[start..].find('}').context("loudnorm JSON missing end brace")? + start + 1;
    let v: Value = serde_json::from_str(&err[start..end]).context("parse loudnorm JSON")?;
    let get = |k: &str| {
        v.get(k)
            .and_then(|x| x.as_str())
            .unwrap_or("0")
            .to_string()
    };
    Ok(LoudnormMeasured {
        input_i: get("input_i"),
        input_tp: get("input_tp"),
        input_lra: get("input_lra"),
        input_thresh: get("input_thresh"),
        target_offset: get("target_offset"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_fps() {
        assert!((parse_fps_str("30000/1001") - 29.97).abs() < 0.01);
        assert!((parse_fps_str("30/1") - 30.0).abs() < 0.001);
    }

    #[test]
    fn test_parse_ebur128() {
        let sample = "
Summary:

  Integrated loudness:
    I:         -16.2 LUFS
    Threshold: -26.5 LUFS

  Loudness range:
    LRA:         6.4 LU

  True peak:
    Peak:       -1.7 dBFS
";
        let info = parse_ebur128_summary(sample);
        assert_eq!(info.integrated_lufs, Some(-16.2));
        assert_eq!(info.lra_lu, Some(6.4));
        assert_eq!(info.true_peak_dbtp, Some(-1.7));
    }

    #[test]
    fn test_hidden_cuts() {
        let cuts = vec![2.0, 5.0, 5.4, 9.0, 9.2, 12.0];
        let h = find_hidden_cut_candidates(&cuts, 0.65);
        assert_eq!(h, vec![5.4, 9.2]);
        assert!(find_hidden_cut_candidates(&[f64::NAN, 1.0, 1.1], 0.65).contains(&1.1));
        assert!(find_hidden_cut_candidates(&cuts, f64::NAN).is_empty());
    }

    #[test]
    fn test_round_and_fps_edge_cases() {
        assert_eq!(round2(f64::NAN), 0.0);
        assert_eq!(round2(f64::INFINITY), 0.0);
        assert_eq!(round3(f64::NEG_INFINITY), 0.0);
        assert_eq!(parse_fps_str("30/0"), 0.0);
        assert_eq!(parse_fps_str("NaN/1"), 0.0);
        assert_eq!(parse_fps_str("-24/1"), 0.0);
    }

    #[test]
    fn test_parse_silence_trailing_and_nonfinite_dur() {
        let s = "silence_start: 10.5\n";
        let spans = parse_silence_spans(s, 15.0);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].duration, 4.5);
        assert!(parse_silence_spans(s, f64::NAN).is_empty());
    }
}
