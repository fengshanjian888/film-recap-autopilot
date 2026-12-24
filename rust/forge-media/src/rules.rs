use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use rayon::prelude::*;
use serde_json::Value;
use walkdir::WalkDir;

use crate::ff::{round2, scan_media};
use crate::types::{BatchCheckReport, CheckMetrics, CheckReport};

#[derive(Debug, Clone, Copy)]
pub enum Profile {
    RecapV5,
    LongV2,
    PureClip,
    Upload,
}

impl Profile {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "recap-v5" | "recap" | "v5" => Ok(Self::RecapV5),
            "long-v2" | "long" | "qiepian" => Ok(Self::LongV2),
            "pure-clip" | "pure" | "clip" => Ok(Self::PureClip),
            "upload" | "publish" => Ok(Self::Upload),
            other => anyhow::bail!(
                "unknown profile '{other}' (use: recap-v5 | long-v2 | pure-clip | upload)"
            ),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::RecapV5 => "recap-v5",
            Self::LongV2 => "long-v2",
            Self::PureClip => "pure-clip",
            Self::Upload => "upload",
        }
    }
}

/// Exact overflow-free VO ratio check matching `rattle_core::check_recap_episode`:
/// `vo_ms * 100 >= total_ms * 70`.
pub(crate) fn vo_meets_70_pct(vo_ms: u64, total_ms: u64) -> bool {
    total_ms > 0 && (vo_ms as u128) * 100u128 >= (total_ms as u128) * 70u128
}

/// Integer basis-points percentage (`0..=10000+` -> `0.00..=100.00+`) using `u128` math.
pub(crate) fn vo_ratio_pct_from_ms(vo_ms: u64, total_ms: u64) -> Option<f64> {
    if total_ms == 0 {
        return None;
    }
    let bps = ((vo_ms as u128) * 10_000u128) / (total_ms as u128);
    Some(bps as f64 / 100.0)
}

fn secs_to_ms_clamped(s: f64) -> Option<u64> {
    if !s.is_finite() || s <= 0.0 {
        return None;
    }
    let ms = (s * 1000.0).round();
    if !ms.is_finite() || ms <= 0.0 {
        return None;
    }
    if ms >= u64::MAX as f64 {
        Some(u64::MAX)
    } else {
        Some(ms as u64)
    }
}

fn parse_vo_ratio_ms(raw: &str, total_duration_s: f64) -> Result<Option<(u64, u64)>> {
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let v: Value = serde_json::from_str(raw).context("parse manifest json")?;

    // Format 1: video-recap timeline.json (`audio.narration[].duration`)
    if let Some(arr) = v
        .get("audio")
        .and_then(|a| a.get("narration"))
        .and_then(|n| n.as_array())
    {
        let vo_s: f64 = arr
            .iter()
            .filter_map(|item| {
                item.get("duration")
                    .or_else(|| item.get("actual_s"))
                    .and_then(|x| x.as_f64())
                    .filter(|d| d.is_finite() && *d > 0.0)
            })
            .sum();
        if let (Some(vo_ms), Some(total_ms)) = (secs_to_ms_clamped(vo_s), secs_to_ms_clamped(total_duration_s)) {
            return Ok(Some((vo_ms, total_ms)));
        }
    }

    // Format 2: V5 storyboard (`segments[]` with `type`/`kind` == "vo"|"narration")
    if let Some(segs) = v.get("segments").and_then(|s| s.as_array()) {
        let mut vo_s = 0.0;
        let mut total_s = 0.0;
        for seg in segs {
            let kind = seg
                .get("kind")
                .or_else(|| seg.get("type"))
                .and_then(|x| x.as_str())
                .unwrap_or("");
            let dur = seg
                .get("duration")
                .or_else(|| seg.get("actual_s"))
                .and_then(|x| x.as_f64())
                .or_else(|| {
                    let st = seg.get("start").and_then(|x| x.as_f64())?;
                    let ed = seg.get("end").and_then(|x| x.as_f64())?;
                    if st.is_finite() && ed.is_finite() {
                        Some((ed - st).max(0.0))
                    } else {
                        None
                    }
                })
                .filter(|d| d.is_finite() && *d > 0.0)
                .unwrap_or(0.0);
            total_s += dur;
            if kind.eq_ignore_ascii_case("vo")
                || kind.eq_ignore_ascii_case("narration")
                || seg.get("vo").is_some()
            {
                vo_s += dur;
            }
        }
        let denom = if total_s.is_finite() && total_s > 0.0 {
            total_s
        } else {
            total_duration_s
        };
        if let (Some(vo_ms), Some(denom_ms)) = (secs_to_ms_clamped(vo_s), secs_to_ms_clamped(denom)) {
            return Ok(Some((vo_ms, denom_ms)));
        }
    }

    Ok(None)
}

/// Compute VO narration ratio from either `video-recap` `timeline.json` OR V5 storyboard JSON.
#[allow(dead_code)]
pub fn compute_vo_ratio(manifest_path: &Path, total_duration_s: f64) -> Result<Option<f64>> {
    let raw = std::fs::read_to_string(manifest_path)
        .with_context(|| format!("read manifest: {}", manifest_path.display()))?;
    let pair = parse_vo_ratio_ms(&raw, total_duration_s)
        .with_context(|| format!("parse manifest json: {}", manifest_path.display()))?;
    Ok(pair.and_then(|(vo_ms, total_ms)| vo_ratio_pct_from_ms(vo_ms, total_ms)))
}

pub fn is_main_account(account: &str, main_account: Option<&str>) -> bool {
    match main_account {
        Some(m) if !m.trim().is_empty() => account.trim() == m.trim(),
        _ => false,
    }
}

pub fn check_single(
    path: &Path,
    profile: Profile,
    account: Option<&str>,
    main_account: Option<&str>,
    tail_tagged: bool,
    manifest: Option<&Path>,
) -> Result<CheckReport> {
    let t0 = Instant::now();
    let scan = scan_media(path, true, 12.0)?;
    let info = &scan.info;
    let mut hard_fails = Vec::new();
    let mut warns = Vec::new();

    if info.width == 0 || info.height == 0 {
        hard_fails.push("missing video stream".to_string());
    }
    if info.audio_codec.is_none() {
        hard_fails.push("missing audio stream".to_string());
    }
    if !info.duration_s.is_finite() || info.duration_s <= 0.0 {
        hard_fails.push("zero/invalid duration".to_string());
    }

    let (vo_ratio, vo_ok) = match manifest {
        Some(mp) => match std::fs::read_to_string(mp)
            .with_context(|| format!("read manifest: {}", mp.display()))
            .and_then(|raw| {
                parse_vo_ratio_ms(&raw, info.duration_s)
                    .with_context(|| format!("parse manifest json: {}", mp.display()))
            }) {
            Ok(Some((vo_ms, total_ms))) => (
                vo_ratio_pct_from_ms(vo_ms, total_ms),
                Some(vo_meets_70_pct(vo_ms, total_ms)),
            ),
            Ok(None) => (None, None),
            Err(e) => {
                hard_fails.push(format!("manifest error: {e}"));
                (None, None)
            }
        },
        None => (None, None),
    };

    // Optional non-main account tail-tag rule (active only when --main-account is specified)
    if let Some(acc) = account
        && main_account.is_some()
        && !is_main_account(acc, main_account)
        && !matches!(profile, Profile::PureClip)
        && !tail_tagged
    {
        warns.push(format!(
            "secondary account '{acc}' may need a custom tail tag (pass --tail-tagged once applied)"
        ));
    }

    match profile {
        Profile::RecapV5 => {
            if info.duration_s < 75.0 {
                hard_fails.push(format!("duration {:.2}s < 75.0s minimum", info.duration_s));
            }
            if let Some(vo) = vo_ratio
                && vo_ok == Some(false)
            {
                hard_fails.push(format!("VO ratio {vo:.2}% < 70.0% minimum"));
            }
            if let Some(lufs) = scan.loudness.integrated_lufs
                && (lufs < -18.0 || lufs > -13.5)
            {
                warns.push(format!("loudness {lufs:.1} LUFS outside V5 range (-16 ± 2)"));
            }
            if let Some(tp) = scan.loudness.true_peak_dbtp
                && tp > -1.0
            {
                warns.push(format!("true peak {tp:.1} dBTP > -1.5 dBTP target"));
            }
            if !scan.black_spans.is_empty() {
                warns.push(format!("{} black span(s) detected", scan.black_spans.len()));
            }
            if !scan.dead_air_spans.is_empty() {
                warns.push(format!(
                    "{} dead-air span(s) (<-85dB >=0.8s)",
                    scan.dead_air_spans.len()
                ));
            }
            if !scan.hidden_cut_candidates.is_empty() {
                warns.push(format!(
                    "{} hidden-cut candidate(s) (<0.65s gap)",
                    scan.hidden_cut_candidates.len()
                ));
            }
        }
        Profile::LongV2 => {
            if info.width != 1080 || info.height != 1920 {
                hard_fails.push(format!(
                    "resolution {}x{} != 1080x1920",
                    info.width, info.height
                ));
            }
            if (info.fps - 30.0).abs() > 0.5 {
                warns.push(format!("fps {:.2} != 30", info.fps));
            }
            if info.pix_fmt != "yuv420p" {
                hard_fails.push(format!("pix_fmt '{}' != yuv420p", info.pix_fmt));
            }
            if info.duration_s < 360.0 {
                warns.push(format!("duration {:.1}s < 6 min long-form floor", info.duration_s));
            }
            if !scan.dead_air_spans.is_empty() {
                hard_fails.push(format!(
                    "{} dead-air tail/gap span(s) (<-85dB >=0.8s)",
                    scan.dead_air_spans.len()
                ));
            }
            if let Some(lufs) = scan.loudness.integrated_lufs
                && (lufs < -16.0 || lufs > -12.0)
            {
                warns.push(format!("loudness {lufs:.1} LUFS outside long-v2 target (-14 ± 2)"));
            }
            if let Some(tp) = scan.loudness.true_peak_dbtp
                && tp > -1.5
            {
                warns.push(format!("true peak {tp:.1} dBTP > -2.2 dBTP target"));
            }
            if info.has_faststart == Some(false) {
                warns.push("missing +faststart (moov after mdat)".to_string());
            }
        }
        Profile::PureClip => {
            if info.duration_s < 75.0 {
                hard_fails.push(format!("duration {:.2}s < 75.0s minimum", info.duration_s));
            }
            if !scan.black_spans.is_empty() {
                warns.push(format!("{} black span(s) detected", scan.black_spans.len()));
            }
        }
        Profile::Upload => {
            if info.size_mb > 50.0 {
                hard_fails.push(format!("file size {:.2} MiB > 50 MiB upload limit", info.size_mb));
            }
            if info.has_faststart == Some(false) {
                warns.push("missing +faststart (moov after mdat)".to_string());
            }
            if let Some(lufs) = scan.loudness.integrated_lufs
                && (lufs < -16.5 || lufs > -12.0)
            {
                warns.push(format!("loudness {lufs:.1} LUFS outside upload target (-14 LUFS)"));
            }
        }
    }

    let ok = hard_fails.is_empty();
    Ok(CheckReport {
        ok,
        profile: profile.name().to_string(),
        path: info.path.clone(),
        hard_fails,
        warns,
        metrics: CheckMetrics {
            duration_s: info.duration_s,
            size_mb: info.size_mb,
            resolution: format!("{}x{}", info.width, info.height),
            fps: info.fps,
            pix_fmt: info.pix_fmt.clone(),
            integrated_lufs: scan.loudness.integrated_lufs,
            true_peak_dbtp: scan.loudness.true_peak_dbtp,
            vo_ratio,
            black_count: scan.black_spans.len(),
            freeze_count: scan.freeze_spans.len(),
            dead_air_count: scan.dead_air_spans.len(),
            hidden_cut_count: scan.hidden_cut_candidates.len(),
            md5: scan.md5.unwrap_or_default(),
        },
        elapsed_s: round2(t0.elapsed().as_secs_f64()),
    })
}

pub fn collect_mp4s(target: &Path) -> Vec<PathBuf> {
    if target.is_file() {
        return vec![target.to_path_buf()];
    }
    let mut files: Vec<PathBuf> = WalkDir::new(target)
        .max_depth(2)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.file_type().is_file()
                && e.path()
                    .extension()
                    .and_then(|x| x.to_str())
                    .map(|x| matches!(x.to_ascii_lowercase().as_str(), "mp4" | "mkv" | "mov"))
                    .unwrap_or(false)
        })
        .map(|e| e.into_path())
        .collect();
    files.sort();
    files
}

pub fn check_batch(
    target: &Path,
    profile: Profile,
    account: Option<&str>,
    main_account: Option<&str>,
    tail_tagged: bool,
    new_album: bool,
    workers: usize,
) -> Result<BatchCheckReport> {
    let t0 = Instant::now();
    let files = collect_mp4s(target);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers.max(1))
        .build()?;

    let mut items: Vec<CheckReport> = pool.install(|| {
        files
            .par_iter()
            .map(|p| {
                check_single(p, profile, account, main_account, tail_tagged, None).unwrap_or_else(|e| CheckReport {
                    ok: false,
                    profile: profile.name().to_string(),
                    path: p.to_string_lossy().to_string(),
                    hard_fails: vec![format!("probe/scan error: {e}")],
                    warns: vec![],
                    metrics: CheckMetrics {
                        duration_s: 0.0,
                        size_mb: 0.0,
                        resolution: "0x0".to_string(),
                        fps: 0.0,
                        pix_fmt: "unknown".to_string(),
                        integrated_lufs: None,
                        true_peak_dbtp: None,
                        vo_ratio: None,
                        black_count: 0,
                        freeze_count: 0,
                        dead_air_count: 0,
                        hidden_cut_count: 0,
                        md5: String::new(),
                    },
                    elapsed_s: 0.0,
                })
            })
            .collect()
    });
    items.sort_by(|a, b| a.path.cmp(&b.path));

    let total_duration_s = round2(
        items
            .iter()
            .map(|i| i.metrics.duration_s)
            .filter(|d| d.is_finite() && *d >= 0.0)
            .sum(),
    );
    let total_duration_min = round2(total_duration_s / 60.0);
    let passed = items.iter().filter(|i| i.ok).count();
    let failed = items.len() - passed;

    let mut md5_map: HashMap<String, Vec<String>> = HashMap::new();
    for it in &items {
        if !it.metrics.md5.is_empty() {
            md5_map
                .entry(it.metrics.md5.clone())
                .or_default()
                .push(it.path.clone());
        }
    }
    let mut duplicate_md5_groups: Vec<Vec<String>> = md5_map
        .into_values()
        .filter(|g| g.len() > 1)
        .collect();
    duplicate_md5_groups.sort();

    let mut album_fails = Vec::new();
    let mut album_warns = Vec::new();

    if !duplicate_md5_groups.is_empty() {
        album_fails.push(format!(
            "{} duplicate MD5 group(s) detected — risk of platform duplicate-content rejection",
            duplicate_md5_groups.len()
        ));
    }
    if new_album {
        if total_duration_s <= 600.0 {
            album_fails.push(format!(
                "new album first-batch duration {total_duration_min:.2} min <= 10.0 min minimum"
            ));
        }
        if matches!(profile, Profile::RecapV5) && items.len() <= 12 {
            album_warns.push(format!(
                "new recap album only has {} eps (rule: avoid stopping at 12 eps; target 40-56 eps)",
                items.len()
            ));
        }
    }

    let ok = failed == 0 && album_fails.is_empty();
    Ok(BatchCheckReport {
        ok,
        profile: profile.name().to_string(),
        account: account.map(|s| s.to_string()),
        episode_count: items.len(),
        total_duration_s,
        total_duration_min,
        passed,
        failed,
        duplicate_md5_groups,
        album_fails,
        album_warns,
        items,
        elapsed_s: round2(t0.elapsed().as_secs_f64()),
    })
}

/// Safe multiline-aware `.env` parser & validator (prevents the `v4_build.py` `fish_key()` bug).
pub fn parse_env_str(raw: &str, path_label: &str) -> serde_json::Value {
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut keys = Vec::new();
    let mut warnings = Vec::new();
    let mut in_multiline: Option<(String, char)> = None;

    for (idx, line) in raw.lines().enumerate() {
        let ln = idx + 1;
        let trimmed = line.trim();
        if let Some((ref key, quote)) = in_multiline {
            if trimmed.ends_with(quote) && !trimmed.ends_with(&format!("\\{quote}")) {
                warnings.push(format!("line {ln}: multiline value closed for '{key}'"));
                in_multiline = None;
            }
            continue;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let body = trimmed.strip_prefix("export ").unwrap_or(trimmed);
        let Some((k, val)) = body.split_once('=') else {
            warnings.push(format!("line {ln}: missing '=' (ignored line)"));
            continue;
        };
        let key = k.trim().to_string();
        if key.is_empty() {
            warnings.push(format!("line {ln}: empty key (ignored line)"));
            continue;
        }
        let val = val.trim();
        let open_q = if val.starts_with('"') {
            Some('"')
        } else if val.starts_with('\'') {
            Some('\'')
        } else {
            None
        };
        if let Some(q) = open_q {
            let closed = val.len() >= 2 && val.ends_with(q) && !val.ends_with(&format!("\\{q}"));
            if !closed {
                in_multiline = Some((key.clone(), q));
                warnings.push(format!("line {ln}: multiline value opened for '{key}'"));
            }
        }
        keys.push(key);
    }
    if let Some((key, _)) = in_multiline {
        warnings.push(format!("EOF reached with unclosed quote for '{key}'"));
    }
    serde_json::json!({
        "ok": warnings.iter().all(|w| !w.contains("unclosed quote")),
        "path": path_label,
        "key_count": keys.len(),
        "keys": keys,
        "warnings": warnings,
    })
}

pub fn validate_env_file(path: &Path) -> Result<serde_json::Value> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("read env file: {}", path.display()))?;
    Ok(parse_env_str(&raw, &path.to_string_lossy()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_main_account() {
        assert!(is_main_account("main_channel", Some("main_channel")));
        assert!(!is_main_account("alt_channel_a", Some("main_channel")));
        assert!(!is_main_account("alt_channel_b", None));
    }

    #[test]
    fn test_vo_ratio_exact_70_and_u64_max() {
        assert!(vo_meets_70_pct(70_000, 100_000));
        assert!(!vo_meets_70_pct(69_999, 100_000));
        assert!(vo_meets_70_pct(52_500, 75_000));
        assert!(!vo_meets_70_pct(0, 0));
        // Overflow-free u64::MAX boundary
        assert!(vo_meets_70_pct(u64::MAX, u64::MAX));
        assert!(vo_meets_70_pct(u64::MAX / 2, u64::MAX / 2));
        assert!(!vo_meets_70_pct(u64::MAX / 2, u64::MAX));
        assert_eq!(vo_ratio_pct_from_ms(u64::MAX, u64::MAX), Some(100.0));
        assert_eq!(vo_ratio_pct_from_ms(70_000, 100_000), Some(70.0));
        assert_eq!(vo_ratio_pct_from_ms(69_999, 100_000), Some(69.99));
        assert_eq!(vo_ratio_pct_from_ms(10, 0), None);
    }

    #[test]
    fn test_parse_vo_ratio_ms_bom_negative_and_corrupt() {
        // UTF-8 BOM + negative duration ignored safely
        let raw = "\u{feff}{\"audio\":{\"narration\":[{\"duration\":70.0},{\"duration\":-10.0}]}}";
        assert_eq!(parse_vo_ratio_ms(raw, 100.0).unwrap(), Some((70_000, 100_000)));
        // Empty JSON object -> None
        assert_eq!(parse_vo_ratio_ms("{}", 100.0).unwrap(), None);
        // Corrupt JSON -> Err
        assert!(parse_vo_ratio_ms("{bad", 100.0).is_err());
        // Non-finite total duration -> None
        assert_eq!(parse_vo_ratio_ms(raw, f64::NAN).unwrap(), None);
    }

    #[test]
    fn test_env_bom_and_multiline_matching_quote() {
        let env = "\u{feff}FISH_KEY=abc\nexport CERT=\"line1\n'not_close'\nline3\"\nEMPTY=\n";
        let v = parse_env_str(env, "test.env");
        assert_eq!(v["ok"], true);
        assert_eq!(v["key_count"], 3);
        assert_eq!(v["keys"][0], "FISH_KEY");
        assert_eq!(v["keys"][1], "CERT");

        let unclosed = "SECRET=\"hello\nworld\n";
        let v2 = parse_env_str(unclosed, "bad.env");
        assert_eq!(v2["ok"], false);
    }
}
