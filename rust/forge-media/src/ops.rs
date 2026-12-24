use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use image::{Rgb, RgbImage, imageops::FilterType};
use rayon::prelude::*;

use crate::ff::{
    escape_ffmpeg_filter_path, file_md5, find_windows_font, has_h264_nvenc, has_hevc_nvenc,
    measure_loudnorm_json, probe_media, round2, scan_media,
};
use crate::rules::{collect_mp4s, is_main_account};
use crate::types::{BenchResult, DedupReceipt, DedupVariant, EncodeReceipt, TailTagReceipt};

/// Exact overflow-free video bitrate calculator (kbps) leaving 6% MP4 container headroom.
/// Mirrors `rattle_core::calc_target_video_kbps` with 100 kbps floor and NaN/Inf/overflow guards.
pub(crate) fn calc_target_video_kbps(max_mb: f64, duration_s: f64, audio_kbps: u32) -> u32 {
    if !max_mb.is_finite() || max_mb <= 0.0 || !duration_s.is_finite() || duration_s < 1.0 {
        return 100;
    }
    let dur_ms = (duration_s * 1000.0).round() as u128;
    if dur_ms < 1_000 {
        return 100;
    }
    let max_mb_x10 = (max_mb * 10.0).round() as u128;
    if max_mb_x10 == 0 {
        return 100;
    }
    // 1 MiB = 1,048,576 bytes = 8,388,608 bits; max_mb_x10 is MB * 10; reserve 6% container overhead.
    let safe_bits = max_mb_x10
        .saturating_mul(8_388_608u128)
        .saturating_mul(94u128)
        / 1_000u128;
    let total_kbps = (safe_bits / dur_ms).min(u32::MAX as u128) as u64;
    total_kbps.saturating_sub(audio_kbps as u64).max(100) as u32
}

fn scale_bitrate_kbps(br: u32, pct: u64) -> (u32, u32) {
    let maxr = ((br as u64).saturating_mul(pct).saturating_add(50) / 100).min(u32::MAX as u64) as u32;
    let buf = maxr.saturating_mul(2);
    (maxr, buf)
}

fn video_encoder_args(encoder: &str, bitrate_kbps: Option<u32>, cq: u32) -> Vec<String> {
    match encoder {
        "h264_nvenc" => {
            let mut v = vec![
                "-c:v".into(),
                "h264_nvenc".into(),
                "-preset".into(),
                "p5".into(),
                "-rc".into(),
                "vbr".into(),
            ];
            if let Some(br) = bitrate_kbps {
                let (maxr, buf) = scale_bitrate_kbps(br, 112);
                // Omit -cq when strict target bitrate/size cap is requested so NVENC respects -b:v/-maxrate.
                v.extend([
                    "-b:v".into(),
                    format!("{br}k"),
                    "-maxrate".into(),
                    format!("{maxr}k"),
                    "-bufsize".into(),
                    format!("{buf}k"),
                ]);
            } else {
                v.extend(["-cq".into(), cq.to_string()]);
            }
            v.extend(["-pix_fmt".into(), "yuv420p".into()]);
            v
        }
        "hevc_nvenc" => {
            let mut v = vec![
                "-c:v".into(),
                "hevc_nvenc".into(),
                "-preset".into(),
                "p5".into(),
                "-rc".into(),
                "vbr".into(),
            ];
            if let Some(br) = bitrate_kbps {
                let (maxr, buf) = scale_bitrate_kbps(br, 112);
                v.extend([
                    "-b:v".into(),
                    format!("{br}k"),
                    "-maxrate".into(),
                    format!("{maxr}k"),
                    "-bufsize".into(),
                    format!("{buf}k"),
                ]);
            } else {
                v.extend(["-cq".into(), (cq + 2).to_string()]);
            }
            v.extend(["-pix_fmt".into(), "yuv420p".into()]);
            v
        }
        _ => {
            let mut v = vec![
                "-c:v".into(),
                "libx264".into(),
                "-preset".into(),
                "medium".into(),
                "-crf".into(),
                cq.to_string(),
            ];
            if let Some(br) = bitrate_kbps {
                let (maxr, buf) = scale_bitrate_kbps(br, 120);
                v.extend([
                    "-maxrate".into(),
                    format!("{maxr}k"),
                    "-bufsize".into(),
                    format!("{buf}k"),
                ]);
            }
            v.extend(["-pix_fmt".into(), "yuv420p".into()]);
            v
        }
    }
}

fn pick_encoder(prefer_hevc: bool, force_cpu: bool) -> &'static str {
    if force_cpu {
        return "libx264";
    }
    if prefer_hevc && has_hevc_nvenc() {
        return "hevc_nvenc";
    }
    if has_h264_nvenc() {
        return "h264_nvenc";
    }
    "libx264"
}

#[allow(clippy::too_many_arguments)]
pub fn encode_smart(
    input: &Path,
    output: &Path,
    max_mb: Option<f64>,
    target_lufs: Option<f64>,
    true_peak: f64,
    cq: u32,
    prefer_hevc: bool,
    force_cpu: bool,
) -> Result<EncodeReceipt> {
    let t0 = Instant::now();
    let info = probe_media(input)?;
    let encoder = pick_encoder(prefer_hevc, force_cpu);

    if let Some(lufs) = target_lufs
        && !lufs.is_finite()
    {
        bail!("loudnorm target must be finite");
    }
    if !true_peak.is_finite() {
        bail!("true_peak must be finite");
    }

    let audio_kbps = if max_mb.map(|m| m.is_finite() && m > 0.0 && m < 8.0).unwrap_or(false) { 128u32 } else { 192u32 };
    let target_v_kbps = max_mb.map(|mb| calc_target_video_kbps(mb, info.duration_s, audio_kbps));

    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let mut args: Vec<String> = vec!["-y".into(), "-hide_banner".into(), "-loglevel".into(), "error".into(), "-i".into(), input.to_string_lossy().into()];
    args.extend(video_encoder_args(encoder, target_v_kbps, cq));

    if let Some(lufs) = target_lufs
        && info.audio_codec.is_some()
    {
        let m = measure_loudnorm_json(input, lufs, true_peak)?;
        let af = format!(
            "loudnorm=I={lufs:.1}:TP={true_peak:.1}:LRA=11:measured_I={}:measured_TP={}:measured_LRA={}:measured_thresh={}:offset={}:linear=true",
            m.input_i, m.input_tp, m.input_lra, m.input_thresh, m.target_offset
        );
        args.extend([
            "-af".into(),
            af,
            "-c:a".into(),
            "aac".into(),
            "-b:a".into(),
            format!("{audio_kbps}k"),
            "-ar".into(),
            "48000".into(),
            "-ac".into(),
            "2".into(),
        ]);
    } else if info.audio_codec.is_some() {
        args.extend([
            "-c:a".into(),
            "aac".into(),
            "-b:a".into(),
            format!("{audio_kbps}k"),
            "-ar".into(),
            "48000".into(),
            "-ac".into(),
            "2".into(),
        ]);
    } else {
        args.push("-an".into());
    }

    args.extend([
        "-movflags".into(),
        "+faststart".into(),
        "-color_primaries".into(),
        "bt709".into(),
        "-color_trc".into(),
        "bt709".into(),
        "-colorspace".into(),
        "bt709".into(),
        output.to_string_lossy().into(),
    ]);

    let out = Command::new("ffmpeg")
        .args(&args)
        .output()
        .context("ffmpeg encode failed")?;
    if !out.status.success() {
        bail!("ffmpeg encode error: {}", String::from_utf8_lossy(&out.stderr).trim());
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let out_bytes = std::fs::metadata(output)?.len();
    Ok(EncodeReceipt {
        ok: true,
        input: input.to_string_lossy().into(),
        output: output.to_string_lossy().into(),
        encoder: encoder.to_string(),
        input_mb: info.size_mb,
        output_mb: round2(out_bytes as f64 / (1024.0 * 1024.0)),
        duration_s: info.duration_s,
        elapsed_s: round2(elapsed_s),
        speed_x: round2(info.duration_s / elapsed_s.max(0.01)),
        target_lufs,
        max_mb,
    })
}

/// Parallel batch 2.5s bottom-right customizable tail-tagger (auto-skips optional `--skip-account`).
#[allow(clippy::too_many_arguments)]
pub fn tail_tag_batch(
    input: &Path,
    out_dir: &Path,
    tag_text: &str,
    account: &str,
    skip_account: Option<&str>,
    workers: usize,
    force_main: bool,
    skip_existing: bool,
    force_cpu: bool,
) -> Result<TailTagReceipt> {
    let t0 = Instant::now();
    if is_main_account(account, skip_account) && !force_main {
        return Ok(TailTagReceipt {
            ok: true,
            tag_text: tag_text.to_string(),
            account: account.to_string(),
            skipped_main_account: true,
            encoder: "none".to_string(),
            processed: 0,
            skipped_existing: 0,
            failed: 0,
            total_output_mb: 0.0,
            elapsed_s: round2(t0.elapsed().as_secs_f64()),
            errors: vec![],
        });
    }

    let font = find_windows_font(false).context("no system TTF/TTC font found for tail-tag drawtext")?;
    let font_esc = escape_ffmpeg_filter_path(&font);
    let safe_text = tag_text.replace('\\', "\\\\").replace(':', "\\:").replace('\'', "\\'");
    let encoder = pick_encoder(false, force_cpu);
    let files = collect_mp4s(input);
    std::fs::create_dir_all(out_dir)?;

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers.max(1))
        .build()?;

    let errors = Mutex::new(Vec::<String>::new());
    let processed = Mutex::new(0usize);
    let skipped = Mutex::new(0usize);
    let total_bytes = Mutex::new(0u64);

    pool.install(|| {
        files.par_iter().for_each(|src| {
            let fname = src.file_name().unwrap_or_default();
            let dst = out_dir.join(fname);
            if skip_existing && dst.is_file() && std::fs::metadata(&dst).map(|m| m.len() > 1024).unwrap_or(false) {
                *skipped.lock().unwrap() += 1;
                return;
            }
            let res = (|| -> Result<u64> {
                let info = probe_media(src)?;
                let start_t = (info.duration_s - 2.5).max(0.0);
                let fontsize = ((info.height.min(info.width) as f64) * 0.042).round().max(18.0) as u32;
                let margin = ((info.width as f64) * 0.03).round().max(14.0) as u32;
                let vf = format!(
                    "drawtext=fontfile='{font_esc}':text='{safe_text}':fontsize={fontsize}:fontcolor=white@0.92:borderw=2:bordercolor=black@0.7:x=w-tw-{margin}:y=h-th-{margin}:enable='gte(t,{start_t:.3})'"
                );
                let mut args: Vec<String> = vec![
                    "-y".into(),
                    "-hide_banner".into(),
                    "-loglevel".into(),
                    "error".into(),
                    "-i".into(),
                    src.to_string_lossy().into(),
                    "-vf".into(),
                    vf,
                ];
                args.extend(video_encoder_args(encoder, None, 22));
                args.extend(["-c:a".into(), "copy".into(), "-movflags".into(), "+faststart".into(), dst.to_string_lossy().into()]);

                let out = Command::new("ffmpeg").args(&args).output()?;
                if !out.status.success() {
                    bail!("{}: {}", src.display(), String::from_utf8_lossy(&out.stderr).trim());
                }
                Ok(std::fs::metadata(&dst)?.len())
            })();
            match res {
                Ok(bytes) => {
                    *processed.lock().unwrap() += 1;
                    *total_bytes.lock().unwrap() += bytes;
                }
                Err(e) => errors.lock().unwrap().push(e.to_string()),
            }
        });
    });

    let errs = errors.into_inner().unwrap();
    let failed = errs.len();
    let bytes = *total_bytes.lock().unwrap();
    Ok(TailTagReceipt {
        ok: failed == 0,
        tag_text: tag_text.to_string(),
        account: account.to_string(),
        skipped_main_account: false,
        encoder: encoder.to_string(),
        processed: *processed.lock().unwrap(),
        skipped_existing: *skipped.lock().unwrap(),
        failed,
        total_output_mb: round2(bytes as f64 / (1024.0 * 1024.0)),
        elapsed_s: round2(t0.elapsed().as_secs_f64()),
        errors: errs,
    })
}

/// Generate 3 clean dedup variants (`01_original`, `02_sharp`, `03_pip1`) with unique MD5s.
pub fn dedup_three(
    input: &Path,
    out_dir: &Path,
    max_mb: Option<f64>,
    force_cpu: bool,
) -> Result<DedupReceipt> {
    let t0 = Instant::now();
    let info = probe_media(input)?;
    let encoder = pick_encoder(false, force_cpu);
    std::fs::create_dir_all(out_dir)?;

    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("clip");

    let target_v_kbps = max_mb.map(|mb| calc_target_video_kbps(mb, info.duration_s, 192));

    let specs: [(&str, Option<&str>); 3] = [
        ("01_original", None),
        ("02_sharp", Some("unsharp=3:3:0.35:3:3:0.0,eq=contrast=1.015:saturation=1.015")),
        ("03_pip1", Some("eq=brightness=0.005:gamma=1.005,drawbox=x=iw-8:y=ih-8:w=4:h=4:color=white@0.05:t=fill")),
    ];

    let mut variants: Vec<DedupVariant> = specs
        .par_iter()
        .map(|(label, vf)| -> Result<DedupVariant> {
            let tv = Instant::now();
            let dst = out_dir.join(format!("{stem}_{label}.mp4"));
            if *label == "01_original" && max_mb.is_none() {
                std::fs::copy(input, &dst)?;
            } else {
                let mut args: Vec<String> = vec![
                    "-y".into(),
                    "-hide_banner".into(),
                    "-loglevel".into(),
                    "error".into(),
                    "-i".into(),
                    input.to_string_lossy().into(),
                ];
                if let Some(f) = vf {
                    args.extend(["-vf".into(), (*f).into()]);
                }
                args.extend(video_encoder_args(encoder, target_v_kbps, 22));
                args.extend([
                    "-c:a".into(),
                    "copy".into(),
                    "-movflags".into(),
                    "+faststart".into(),
                    dst.to_string_lossy().into(),
                ]);
                let out = Command::new("ffmpeg").args(&args).output()?;
                if !out.status.success() {
                    bail!("dedup {label} failed: {}", String::from_utf8_lossy(&out.stderr).trim());
                }
            }
            let size_mb = round2(std::fs::metadata(&dst)?.len() as f64 / (1024.0 * 1024.0));
            let md5 = file_md5(&dst)?;
            Ok(DedupVariant {
                variant: label.to_string(),
                path: dst.to_string_lossy().into(),
                size_mb,
                md5,
                elapsed_s: round2(tv.elapsed().as_secs_f64()),
            })
        })
        .collect::<Result<Vec<_>>>()?;

    variants.sort_by(|a, b| a.variant.cmp(&b.variant));
    let unique: HashSet<_> = variants.iter().map(|v| v.md5.as_str()).collect();
    let all_unique = unique.len() == variants.len();

    Ok(DedupReceipt {
        ok: all_unique,
        input: input.to_string_lossy().into(),
        encoder: encoder.to_string(),
        all_unique_md5: all_unique,
        variants,
        elapsed_s: round2(t0.elapsed().as_secs_f64()),
    })
}

/// Minimal 3x5 bitmap glyphs for crisp dependency-free timestamps on contact sheets.
fn glyph_3x5(ch: char) -> [u8; 5] {
    match ch {
        '0' => [0b111, 0b101, 0b101, 0b101, 0b111],
        '1' => [0b010, 0b110, 0b010, 0b010, 0b111],
        '2' => [0b111, 0b001, 0b111, 0b100, 0b111],
        '3' => [0b111, 0b001, 0b111, 0b001, 0b111],
        '4' => [0b101, 0b101, 0b111, 0b001, 0b001],
        '5' => [0b111, 0b100, 0b111, 0b001, 0b111],
        '6' => [0b111, 0b100, 0b111, 0b101, 0b111],
        '7' => [0b111, 0b001, 0b001, 0b010, 0b010],
        '8' => [0b111, 0b101, 0b111, 0b101, 0b111],
        '9' => [0b111, 0b101, 0b111, 0b001, 0b111],
        ':' => [0b000, 0b010, 0b000, 0b010, 0b000],
        '.' => [0b000, 0b000, 0b000, 0b000, 0b010],
        _ => [0b000, 0b000, 0b000, 0b000, 0b000],
    }
}

fn draw_badge(img: &mut RgbImage, text: &str, x0: u32, y0: u32) {
    let scale = 2u32;
    let pad = 4u32;
    let tw = (text.len() as u32) * 4 * scale;
    let th = 5 * scale;
    let bw = tw + pad * 2;
    let bh = th + pad * 2;
    for y in y0..(y0 + bh).min(img.height()) {
        for x in x0..(x0 + bw).min(img.width()) {
            let p = img.get_pixel(x, y);
            img.put_pixel(x, y, Rgb([p[0] / 4, p[1] / 4, p[2] / 4]));
        }
    }
    for (ci, ch) in text.chars().enumerate() {
        let rows = glyph_3x5(ch);
        let gx = x0 + pad + (ci as u32) * 4 * scale;
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..3u32 {
                if (bits >> (2 - rx)) & 1 == 1 {
                    for dy in 0..scale {
                        for dx in 0..scale {
                            let px = gx + rx * scale + dx;
                            let py = y0 + pad + (ry as u32) * scale + dy;
                            if px < img.width() && py < img.height() {
                                img.put_pixel(px, py, Rgb([255, 255, 255]));
                            }
                        }
                    }
                }
            }
        }
    }
}

fn fmt_ts(sec: f64) -> String {
    let s = if sec.is_finite() { sec.max(0.0) } else { 0.0 };
    let m = (s / 60.0).floor() as u32;
    let r = s - (m as f64) * 60.0;
    format!("{m:02}:{r:04.1}")
}

/// Fast parallel contact-sheet generator stitched purely in Rust (zero Pillow/Node).
pub fn build_contact_sheet(
    video: &Path,
    output: &Path,
    cols: u32,
    rows: u32,
    tile_w: u32,
) -> Result<serde_json::Value> {
    let t0 = Instant::now();
    let info = probe_media(video)?;
    let cols = cols.max(1);
    let rows = rows.max(1);
    let tile_w = tile_w.max(16);
    let n = (cols.saturating_mul(rows)).max(1) as usize;
    let tile_h = ((tile_w as f64 * info.height.max(1) as f64) / info.width.max(1) as f64)
        .round()
        .max(60.0) as u32;
    let tile_h = if tile_h % 2 == 1 { tile_h + 1 } else { tile_h };

    let dur = if info.duration_s.is_finite() && info.duration_s > 0.0 {
        info.duration_s
    } else {
        0.0
    };
    let times: Vec<f64> = (0..n)
        .map(|i| dur * ((i as f64 + 0.5) / n as f64))
        .collect();

    let tmp_dir = std::env::temp_dir().join(format!("forge_sheet_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir)?;

    let frames: Vec<(usize, f64, PathBuf)> = times
        .par_iter()
        .enumerate()
        .map(|(i, &t)| -> Result<(usize, f64, PathBuf)> {
            let p = tmp_dir.join(format!("f_{i:03}.jpg"));
            let out = Command::new("ffmpeg")
                .args([
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    &format!("{t:.3}"),
                    "-i",
                ])
                .arg(video)
                .args([
                    "-frames:v",
                    "1",
                    "-vf",
                    &format!("scale={tile_w}:{tile_h}"),
                    "-q:v",
                    "3",
                ])
                .arg(&p)
                .output()?;
            if !out.status.success() {
                bail!("frame extract failed at {t:.2}s");
            }
            Ok((i, t, p))
        })
        .collect::<Result<Vec<_>>>()?;

    let gap = 4u32;
    let canvas_w = cols * tile_w + (cols + 1) * gap;
    let canvas_h = rows * tile_h + (rows + 1) * gap;
    let mut canvas = RgbImage::from_pixel(canvas_w, canvas_h, Rgb([18, 18, 22]));

    for (i, t, p) in &frames {
        let mut img = image::open(p)
            .with_context(|| format!("decode frame {}", p.display()))?
            .to_rgb8();
        if img.width() != tile_w || img.height() != tile_h {
            img = image::imageops::resize(&img, tile_w, tile_h, FilterType::Triangle);
        }
        draw_badge(&mut img, &fmt_ts(*t), 6, 6);
        let c = (*i as u32) % cols;
        let r = (*i as u32) / cols;
        let ox = gap + c * (tile_w + gap);
        let oy = gap + r * (tile_h + gap);
        image::imageops::overlay(&mut canvas, &img, ox as i64, oy as i64);
    }

    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    canvas.save(output)?;
    let _ = std::fs::remove_dir_all(&tmp_dir);

    Ok(serde_json::json!({
        "ok": true,
        "video": video.to_string_lossy(),
        "output": output.to_string_lossy(),
        "grid": format!("{cols}x{rows}"),
        "tiles": n,
        "sheet_size": format!("{canvas_w}x{canvas_h}"),
        "elapsed_s": round2(t0.elapsed().as_secs_f64()),
    }))
}

/// Real side-by-side benchmark: `scan` speed + `h264_nvenc` vs `libx264` on a real clip.
pub fn run_bench(input: &Path) -> Result<BenchResult> {
    let scan = scan_media(input, false, 12.0)?;
    let dur = scan.info.duration_s;
    let tmp = std::env::temp_dir().join(format!("forge_bench_{}", std::process::id()));
    std::fs::create_dir_all(&tmp)?;

    let x264_out = tmp.join("x264.mp4");
    let x264_rec = encode_smart(input, &x264_out, None, None, -1.5, 22, false, true)?;

    let nvenc_ok = has_h264_nvenc();
    let (nvenc_elapsed_s, nvenc_speed_x, nvenc_size_mb, speedup) = if nvenc_ok {
        let nv_out = tmp.join("nvenc.mp4");
        let nv_rec = encode_smart(input, &nv_out, None, None, -1.5, 22, false, false)?;
        let sp = round2(x264_rec.elapsed_s / nv_rec.elapsed_s.max(0.01));
        (
            Some(nv_rec.elapsed_s),
            Some(nv_rec.speed_x),
            Some(nv_rec.output_mb),
            Some(sp),
        )
    } else {
        (None, None, None, None)
    };

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(BenchResult {
        input: input.to_string_lossy().into(),
        duration_s: dur,
        scan_elapsed_s: scan.elapsed_s,
        nvenc_available: nvenc_ok,
        nvenc_elapsed_s,
        nvenc_speed_x,
        nvenc_size_mb,
        x264_elapsed_s: x264_rec.elapsed_s,
        x264_speed_x: x264_rec.speed_x,
        x264_size_mb: x264_rec.output_mb,
        speedup_vs_x264: speedup,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calc_target_video_kbps_matches_rattle_core() {
        // 48.0 MiB over 120s with 192 kbps audio -> safe total ~3154 - 192 = 2962 kbps
        let br_48 = calc_target_video_kbps(48.0, 120.0, 192);
        assert!((2_900..=3_100).contains(&br_48), "br_48={br_48}");
        // Tight / zero / NaN / Inf / negative cases all safely floor at 100 kbps
        assert_eq!(calc_target_video_kbps(40.0, 0.0, 128), 100);
        assert_eq!(calc_target_video_kbps(0.0, 95.0, 128), 100);
        assert_eq!(calc_target_video_kbps(-5.0, 95.0, 128), 100);
        assert_eq!(calc_target_video_kbps(0.04, 95.0, 128), 100); // rounds to 0 x10
        assert_eq!(calc_target_video_kbps(0.5, 120.0, 192), 100); // total < audio
        assert_eq!(calc_target_video_kbps(f64::NAN, 120.0, 192), 100);
        assert_eq!(calc_target_video_kbps(f64::INFINITY, 120.0, 192), 100);
        assert_eq!(calc_target_video_kbps(48.0, f64::NAN, 192), 100);
        assert_eq!(calc_target_video_kbps(48.0, f64::INFINITY, 192), 100);
        assert_eq!(calc_target_video_kbps(48.0, 0.5, 192), 100);
        // Huge finite value must not panic/overflow
        assert_eq!(calc_target_video_kbps(1e35, 120.0, 192), u32::MAX - 192);
    }

    #[test]
    fn test_scale_bitrate_no_overflow() {
        let (maxr, buf) = scale_bitrate_kbps(u32::MAX, 112);
        assert_eq!(maxr, u32::MAX);
        assert_eq!(buf, u32::MAX);
        assert_eq!(scale_bitrate_kbps(1000, 112), (1120, 2240));
    }

    #[test]
    fn test_fmt_ts_nonfinite() {
        assert_eq!(fmt_ts(f64::NAN), "00:00.0");
        assert_eq!(fmt_ts(f64::INFINITY), "00:00.0");
        assert_eq!(fmt_ts(-3.0), "00:00.0");
        assert_eq!(fmt_ts(62.5), "01:02.5");
    }
}
