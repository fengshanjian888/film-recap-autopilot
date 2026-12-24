use std::collections::HashSet;
use std::path::Path;
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};
use regex::Regex;
use serde::Serialize;
use serde_json::Value;

use crate::ff::{round2, round3};
use crate::rules::{vo_meets_70_pct, vo_ratio_pct_from_ms};

/// Half-open interval overlap check `[a_start_ms, a_end_ms)` vs `[b_start_ms, b_end_ms)`.
/// Matches `rattle_core::intervals_overlap` verbatim: touching boundaries do NOT overlap.
pub(crate) fn intervals_overlap(a_start_ms: u64, a_end_ms: u64, b_start_ms: u64, b_end_ms: u64) -> bool {
    if a_end_ms <= a_start_ms || b_end_ms <= b_start_ms {
        return false;
    }
    a_start_ms < b_end_ms && b_start_ms < a_end_ms
}

fn secs_to_ms_opt(s: f64) -> Option<u64> {
    if !s.is_finite() || s < 0.0 {
        return None;
    }
    let ms = (s * 1000.0).round();
    if !ms.is_finite() || ms < 0.0 {
        return None;
    }
    Some(ms.min(u64::MAX as f64) as u64)
}

#[derive(Debug, Clone, Serialize)]
pub struct EvidenceCue {
    pub id: String,
    pub start_s: f64,
    pub end_s: f64,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct EvidenceSlice {
    pub source: String,
    pub total_cues: usize,
    pub matched_cues: usize,
    pub window: Option<String>,
    pub compact_lines: Vec<String>,
}

fn parse_srt_time(s: &str) -> Option<f64> {
    let norm = s.trim().replace(',', ".");
    let parts: Vec<&str> = norm.split(':').collect();
    if parts.len() != 3 {
        return None;
    }
    let h: f64 = parts[0].parse().ok()?;
    let m: f64 = parts[1].parse().ok()?;
    let sec: f64 = parts[2].parse().ok()?;
    let total = h * 3600.0 + m * 60.0 + sec;
    if total.is_finite() && h >= 0.0 && m >= 0.0 && sec >= 0.0 {
        Some(total)
    } else {
        None
    }
}

fn fmt_mmss(sec: f64) -> String {
    let s = if sec.is_finite() { sec.max(0.0) } else { 0.0 };
    let m = (s / 60.0).floor() as u32;
    let r = s - (m as f64) * 60.0;
    format!("{m:02}:{r:04.1}")
}

pub fn load_cues(path: &Path) -> Result<Vec<EvidenceCue>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("read transcript/srt: {}", path.display()))?;
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "json" {
        let v: Value = serde_json::from_str(raw).context("parse transcript json")?;
        let arr = v
            .get("segments")
            .or_else(|| v.get("cues"))
            .or_else(|| v.get("lines"))
            .and_then(|a| a.as_array())
            .or_else(|| v.as_array())
            .context("JSON must contain segments/cues/lines array")?;
        let mut out = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let st = item
                .get("start")
                .or_else(|| item.get("start_s"))
                .and_then(|x| x.as_f64())
                .filter(|x| x.is_finite())
                .unwrap_or(0.0);
            let ed = item
                .get("end")
                .or_else(|| item.get("end_s"))
                .and_then(|x| x.as_f64())
                .filter(|x| x.is_finite())
                .unwrap_or(st);
            let text = item
                .get("text")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .replace('\n', " ")
                .trim()
                .to_string();
            let id = item
                .get("id")
                .and_then(|x| x.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("L{:03}", i + 1));
            out.push(EvidenceCue {
                id,
                start_s: round3(st),
                end_s: round3(ed),
                text,
            });
        }
        return Ok(out);
    }

    // Parse SRT / VTT
    static RE_TS: OnceLock<Regex> = OnceLock::new();
    let re_ts = RE_TS.get_or_init(|| {
        Regex::new(r"(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})")
            .unwrap()
    });
    let mut cues = Vec::new();
    let mut idx = 0usize;
    let normalized = raw.replace("\r\n", "\n");
    for block in normalized.split("\n\n") {
        let lines: Vec<&str> = block.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
        if lines.is_empty() {
            continue;
        }
        if let Some(ts_pos) = lines.iter().position(|l| re_ts.is_match(l)) {
            let caps = re_ts.captures(lines[ts_pos]).unwrap();
            let st = parse_srt_time(&caps[1]).unwrap_or(0.0);
            let ed = parse_srt_time(&caps[2]).unwrap_or(st);
            let text = lines[ts_pos + 1..].join(" ").trim().to_string();
            if !text.is_empty() {
                idx += 1;
                cues.push(EvidenceCue {
                    id: format!("L{idx:03}"),
                    start_s: round3(st),
                    end_s: round3(ed),
                    text,
                });
            }
        }
    }
    Ok(cues)
}

pub fn slice_evidence(
    path: &Path,
    window: Option<&str>,
    pad_s: f64,
    max_lines: usize,
) -> Result<EvidenceSlice> {
    if !pad_s.is_finite() {
        bail!("pad_s must be finite");
    }
    let cues = load_cues(path)?;
    let total = cues.len();
    let (win_label, filtered): (Option<String>, Vec<&EvidenceCue>) = if let Some(w) = window {
        let (a_s, b_s) = w
            .split_once(':')
            .context("window format must be START:END (seconds)")?;
        let a = a_s.trim().parse::<f64>()?;
        let b = b_s.trim().parse::<f64>()?;
        if !a.is_finite() || !b.is_finite() {
            bail!("window values must be finite");
        }
        if b < a {
            bail!("window end must be >= start");
        }
        let pad = pad_s.max(0.0);
        let st = (a - pad).max(0.0);
        let ed = b + pad;
        let win_st_ms = secs_to_ms_opt(st).unwrap_or(0);
        let win_ed_ms = secs_to_ms_opt(ed).unwrap_or(win_st_ms);
        (
            Some(format!("{st:.1}:{ed:.1}")),
            cues.iter()
                .filter(|c| {
                    let (Some(cs), Some(ce)) = (secs_to_ms_opt(c.start_s), secs_to_ms_opt(c.end_s)) else {
                        return false;
                    };
                    if win_ed_ms > win_st_ms {
                        intervals_overlap(cs, ce, win_st_ms, win_ed_ms)
                    } else {
                        cs <= win_st_ms && win_st_ms <= ce
                    }
                })
                .collect(),
        )
    } else {
        (None, cues.iter().collect())
    };

    let compact_lines: Vec<String> = filtered
        .into_iter()
        .take(max_lines.max(1))
        .map(|c| {
            format!(
                "[{} {}-{}] {}",
                c.id,
                fmt_mmss(c.start_s),
                fmt_mmss(c.end_s),
                c.text
            )
        })
        .collect();

    Ok(EvidenceSlice {
        source: path.to_string_lossy().into(),
        total_cues: total,
        matched_cues: compact_lines.len(),
        window: win_label,
        compact_lines,
    })
}

fn count_spoken_units(text: &str) -> usize {
    text.chars()
        .filter(|c| c.is_alphanumeric() || ('\u{4e00}'..='\u{9fff}').contains(c))
        .count()
}

const CLICHE_PATTERNS: &[&str] = &[
    "值得注意的是",
    "众所周知",
    "让我们一起",
    "接下来让我们",
    "这一刻让人",
    "毫无疑问",
    "总而言之",
    "命运的齿轮",
    "令人唏嘘不已",
    "话不多说",
];

#[derive(Debug, Clone, Serialize)]
pub struct VoLintReport {
    pub ok: bool,
    pub path: String,
    pub segment_count: usize,
    pub spoken_units: usize,
    pub estimated_vo_s: f64,
    pub target_duration_s: Option<f64>,
    pub estimated_vo_ratio: Option<f64>,
    pub opening_chars: usize,
    pub duplicate_sentences: Vec<String>,
    pub cliche_hits: Vec<String>,
    pub hard_fails: Vec<String>,
    pub warns: Vec<String>,
}

/// Fast deterministic narration script linter (saves LLM retries before TTS/render).
pub fn lint_vo(path: &Path, target_duration_s: Option<f64>, cps: f64) -> Result<VoLintReport> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("read script: {}", path.display()))?;
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    let mut lines = Vec::new();
    if path.extension().and_then(|e| e.to_str()).unwrap_or("").eq_ignore_ascii_case("json") {
        let v: Value = serde_json::from_str(raw).context("parse script json")?;
        if let Some(segs) = v.get("segments").and_then(|s| s.as_array()) {
            for s in segs {
                if let Some(vo) = s.get("vo").and_then(|x| x.as_str()) {
                    lines.push(vo.trim().to_string());
                }
            }
        } else if let Some(narr) = v
            .get("audio")
            .and_then(|a| a.get("narration"))
            .and_then(|n| n.as_array())
        {
            for n in narr {
                if let Some(t) = n
                    .get("text")
                    .or_else(|| n.get("spoken_text"))
                    .and_then(|x| x.as_str())
                {
                    lines.push(t.trim().to_string());
                }
            }
        }
    } else {
        for l in raw.lines() {
            let t = l.trim();
            if !t.is_empty() && !t.starts_with('#') {
                lines.push(t.to_string());
            }
        }
    }

    let mut spoken_units = 0usize;
    let mut seen = HashSet::new();
    let mut dups = Vec::new();
    let mut cliches = Vec::new();

    for l in &lines {
        spoken_units += count_spoken_units(l);
        if l.chars().count() >= 8 && !seen.insert(l.as_str()) {
            dups.push(l.clone());
        }
        for p in CLICHE_PATTERNS {
            if l.contains(p) {
                cliches.push(p.to_string());
            }
        }
    }
    cliches.sort();
    cliches.dedup();

    let eff_cps = if cps.is_finite() { cps.max(2.0) } else { bail!("cps must be finite") };
    if target_duration_s.is_some_and(|d| !d.is_finite()) {
        bail!("target_duration_s must be finite");
    }
    let estimated_vo_s = round2(spoken_units as f64 / eff_cps);
    let vo_ms = secs_to_ms_opt(estimated_vo_s).unwrap_or(0);
    let total_ms = target_duration_s
        .filter(|d| *d > 0.0)
        .and_then(secs_to_ms_opt);
    let estimated_vo_ratio = total_ms.and_then(|tm| vo_ratio_pct_from_ms(vo_ms, tm));
    let opening_chars = lines.first().map(|s| count_spoken_units(s)).unwrap_or(0);

    let mut hard_fails = Vec::new();
    let mut warns = Vec::new();
    if lines.is_empty() {
        hard_fails.push("no narration text found".to_string());
    }
    if let Some(d) = target_duration_s
        && d < 75.0
    {
        hard_fails.push(format!("target duration {d:.1}s < 75s minimum"));
    }
    if let (Some(r), Some(tm)) = (estimated_vo_ratio, total_ms) {
        if !vo_meets_70_pct(vo_ms, tm) {
            hard_fails.push(format!("estimated VO ratio {r:.2}% < 70.0% minimum"));
        } else if r > 105.0 {
            warns.push(format!("estimated VO ratio {r:.2}% exceeds target duration (risk of overflow)"));
        }
    }
    if opening_chars > 32 {
        warns.push(format!(
            "opening hook line has {opening_chars} units (>32, consider tighter first-3s hook)"
        ));
    }
    if !dups.is_empty() {
        warns.push(format!("{} duplicate narration line(s)", dups.len()));
    }
    if !cliches.is_empty() {
        warns.push(format!("AI cliché phrase(s): {}", cliches.join("、")));
    }

    Ok(VoLintReport {
        ok: hard_fails.is_empty(),
        path: path.to_string_lossy().into(),
        segment_count: lines.len(),
        spoken_units,
        estimated_vo_s,
        target_duration_s,
        estimated_vo_ratio,
        opening_chars,
        duplicate_sentences: dups,
        cliche_hits: cliches,
        hard_fails,
        warns,
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct SubCheckReport {
    pub ok: bool,
    pub path: String,
    pub cue_count: usize,
    pub overlaps: Vec<String>,
    pub long_lines: Vec<String>,
    pub fast_cues: Vec<String>,
    pub invalid_ranges: Vec<String>,
}

pub(crate) fn check_cues(cues: &[EvidenceCue], path_label: &str, max_chars: usize, max_cps: f64) -> SubCheckReport {
    let mut overlaps = Vec::new();
    let mut long_lines = Vec::new();
    let mut fast_cues = Vec::new();
    let mut invalid_ranges = Vec::new();

    let mut valid_for_overlap: Vec<(&EvidenceCue, u64, u64)> = Vec::with_capacity(cues.len());
    for c in cues {
        let dur = c.end_s - c.start_s;
        if !c.start_s.is_finite() || !c.end_s.is_finite() || c.start_s < 0.0 || dur <= 0.05 {
            invalid_ranges.push(format!("{} ({:.3}-{:.3})", c.id, c.start_s, c.end_s));
        } else if let (Some(st_ms), Some(ed_ms)) = (secs_to_ms_opt(c.start_s), secs_to_ms_opt(c.end_s)) {
            valid_for_overlap.push((c, st_ms, ed_ms));
        }
        let units = count_spoken_units(&c.text);
        if units > max_chars {
            long_lines.push(format!("{}({}ch)", c.id, units));
        }
        if max_cps.is_finite() && max_cps > 0.0 && dur.is_finite() && dur > 0.2 && (units as f64 / dur) > max_cps {
            fast_cues.push(format!("{}({:.1}c/s)", c.id, units as f64 / dur));
        }
    }

    valid_for_overlap.sort_by_key(|&(_, st, ed)| (st, ed));
    let mut max_prev: Option<(&EvidenceCue, u64, u64)> = None;
    for item in valid_for_overlap {
        if let Some((prev, p_st, p_ed)) = max_prev {
            if intervals_overlap(p_st, p_ed, item.1, item.2) {
                overlaps.push(format!(
                    "{}({:.3})<{}({:.3})",
                    prev.id, prev.end_s, item.0.id, item.0.start_s
                ));
            }
            if item.2 > p_ed {
                max_prev = Some(item);
            }
        } else {
            max_prev = Some(item);
        }
    }

    let ok = overlaps.is_empty() && invalid_ranges.is_empty();
    SubCheckReport {
        ok,
        path: path_label.to_string(),
        cue_count: cues.len(),
        overlaps,
        long_lines,
        fast_cues,
        invalid_ranges,
    }
}

/// Fast SRT/JSON subtitle timing & readability validator.
pub fn check_subtitles(path: &Path, max_chars: usize, max_cps: f64) -> Result<SubCheckReport> {
    let cues = load_cues(path)?;
    if cues.is_empty() {
        bail!("no subtitle cues found in {}", path.display());
    }
    Ok(check_cues(&cues, &path.to_string_lossy(), max_chars, max_cps))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_srt_time() {
        assert!((parse_srt_time("00:01:02,500").unwrap() - 62.5).abs() < 0.001);
        assert_eq!(count_spoken_units("你好，世界！2026"), 8);
    }

    #[test]
    fn test_intervals_overlap_half_open() {
        assert!(!intervals_overlap(0, 3_000, 3_000, 6_000)); // touching
        assert!(intervals_overlap(0, 3_001, 3_000, 6_000));  // 1ms overlap
        assert!(intervals_overlap(1_000, 9_000, 2_000, 4_000)); // nested
        assert!(!intervals_overlap(5_000, 8_000, 1_000, 4_000)); // disjoint
        assert!(!intervals_overlap(5_000, 5_000, 4_000, 6_000)); // empty
    }

    #[test]
    fn test_check_cues_touching_vs_1ms_and_nested() {
        let touching = vec![
            EvidenceCue { id: "L001".into(), start_s: 0.0, end_s: 3.0, text: "你好".into() },
            EvidenceCue { id: "L002".into(), start_s: 3.0, end_s: 6.0, text: "世界".into() },
        ];
        assert!(check_cues(&touching, "t.srt", 18, 8.5).ok);

        let one_ms = vec![
            EvidenceCue { id: "L001".into(), start_s: 0.0, end_s: 3.001, text: "你好".into() },
            EvidenceCue { id: "L002".into(), start_s: 3.0, end_s: 6.0, text: "世界".into() },
        ];
        let rep = check_cues(&one_ms, "o.srt", 18, 8.5);
        assert!(!rep.ok);
        assert_eq!(rep.overlaps.len(), 1);

        // Unsorted + nested overlap
        let nested = vec![
            EvidenceCue { id: "L001".into(), start_s: 1.0, end_s: 9.0, text: "长句".into() },
            EvidenceCue { id: "L002".into(), start_s: 2.0, end_s: 3.0, text: "嵌套一".into() },
            EvidenceCue { id: "L003".into(), start_s: 4.0, end_s: 5.0, text: "嵌套二".into() },
            EvidenceCue { id: "L004".into(), start_s: 2.0, end_s: 1.0, text: "反向".into() },
            EvidenceCue { id: "L005".into(), start_s: f64::NAN, end_s: 3.0, text: "无效".into() },
        ];
        let rep2 = check_cues(&nested, "n.srt", 18, 8.5);
        assert!(!rep2.ok);
        assert_eq!(rep2.overlaps.len(), 2);
        assert_eq!(rep2.invalid_ranges.len(), 2);
    }
}
