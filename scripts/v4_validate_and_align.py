"""通用 V4 分镜自动化校验 + 英文原声词级对齐 + 单场景防穿帮清洗脚本。

用法：
  python v4_validate_and_align.py --project-dir <PROJ> --eps 1 2 3 --fix --no-align
  python v4_validate_and_align.py --project-dir <PROJ> --wave 1 --fix
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_common  # noqa: E402

_WHISPER = None
_AUDIO_CACHE: dict[int, tuple[np.ndarray, int]] = {}


def get_whisper(proj: dict):
    global _WHISPER
    if _WHISPER is None:
        if proj["asr_pkg"].is_dir() and str(proj["asr_pkg"]) not in sys.path:
            sys.path.insert(0, str(proj["asr_pkg"]))
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        from faster_whisper import WhisperModel
        dev, ctype = "cpu", "int8"
        cdir = os.environ.get("V4_CUDA_DIR", "").strip()
        if cdir and (Path(cdir) / "nvidia").is_dir():
            for b in (Path(cdir) / "nvidia").glob("*/bin"):
                if b.is_dir():
                    os.add_dll_directory(str(b))
                    os.environ["PATH"] = str(b) + os.pathsep + os.environ.get("PATH", "")
            dev, ctype = "cuda", "float16"
        try:
            _WHISPER = WhisperModel(
                "small", device=dev, compute_type=ctype, cpu_threads=4,
                download_root=str(proj["whisper_dir"]), local_files_only=True,
            )
        except Exception:
            _WHISPER = WhisperModel(
                "small", device="cpu", compute_type="int8", cpu_threads=4,
                download_root=str(proj["whisper_dir"]), local_files_only=True,
            )
    return _WHISPER


def load_src_audio_16k(proj: dict, cid: int) -> np.ndarray:
    if cid in _AUDIO_CACHE:
        return _AUDIO_CACHE[cid][0]
    pdir = proj["project_dir"]
    cache = pdir / "_src_audio"
    cache.mkdir(exist_ok=True)
    wav48 = cache / f"tv{cid:02d}_48k.wav"
    if not wav48.is_file():
        src = pdir / "_tv_cache" / f"tv{cid:02d}.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", "highpass=f=70,lowpass=f=10000",
             "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", str(wav48)],
            check=True,
        )
    with wave.open(str(wav48), "rb") as wf:
        samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    a16 = samples[::3].astype(np.float32)
    a16 *= 1.0 / 32768.0
    if len(_AUDIO_CACHE) >= 2:
        _AUDIO_CACHE.clear()
    _AUDIO_CACHE[cid] = (a16, 16000)
    return a16


def align_orig_segment(proj: dict, cid: int, seg: dict, tv_dur: float) -> tuple[bool, str]:
    a0, b0 = float(seg["src"][0]), float(seg["src"][1])
    a0 = max(0.2, min(a0, tv_dur - 1.5))
    b0 = max(a0 + 1.2, min(b0, tv_dur - 0.2))
    a16 = load_src_audio_16k(proj, cid)
    pad = 1.6
    win_s = max(0.0, a0 - pad)
    win_e = min(len(a16) / 16000.0, b0 + pad)
    chunk = a16[int(win_s * 16000): int(win_e * 16000)]
    if len(chunk) < 1600:
        return False, "audio too short"

    wm = get_whisper(proj)
    src_lang = proj.get("source_lang", "en")
    t_lang = None if src_lang in ("", "auto") else src_lang
    segs, _ = wm.transcribe(chunk, language=t_lang, word_timestamps=True, beam_size=1, vad_filter=False)
    words = []
    for s in segs:
        for w in (s.words or []):
            tok = (w.word or "").strip()
            if tok:
                words.append((win_s + float(w.start), win_s + float(w.end), tok))
    if not words:
        return False, "no en words detected"

    chosen = []
    for idx, (ws, we, tok) in enumerate(words):
        ov = max(0.0, min(we, b0) - max(ws, a0))
        wlen = max(0.04, we - ws)
        mid = (ws + we) * 0.5
        if (a0 - 0.10 <= mid <= b0 + 0.10) or (ov / wlen >= 0.55):
            chosen.append(idx)
    if not chosen:
        return False, "no words inside window"

    i0, i1 = chosen[0], chosen[-1]
    first_s, last_e = words[i0][0], words[i1][1]
    prev_e = words[i0 - 1][1] if i0 > 0 else win_s
    next_s = words[i1 + 1][0] if i1 + 1 < len(words) else win_e

    gap_in = first_s - prev_e
    if gap_in >= 0.24:
        new_a = first_s - min(0.14, gap_in * 0.45)
    elif gap_in >= 0.04:
        new_a = prev_e + gap_in * 0.55
    else:
        new_a = max(prev_e, first_s - 0.02)

    gap_out = next_s - last_e
    if gap_out >= 0.28:
        new_b = last_e + min(0.16, gap_out * 0.45)
    elif gap_out >= 0.04:
        new_b = last_e + gap_out * 0.45
    else:
        new_b = min(next_s, last_e + 0.02)

    new_a = round(max(0.1, new_a), 2)
    new_b = round(min(tv_dur - 0.1, new_b), 2)
    if new_b - new_a < 1.2:
        return False, f"aligned span too short ({new_b - new_a:.2f}s)"
    if abs(new_a - a0) > 1.3 or abs(new_b - b0) > 1.3:
        return False, f"drift too large ({a0:.2f}->{new_a:.2f}, {b0:.2f}->{new_b:.2f})"

    seg["src"] = [new_a, new_b]
    seg["snap"] = False

    subs = seg.get("subs") or []
    if subs:
        clean_subs = []
        for item in subs:
            s0, s1, txt = float(item[0]), float(item[1]), str(item[2]).strip()
            s0 = max(new_a + 0.04, min(s0, new_b - 0.35))
            s1 = max(s0 + 0.3, min(s1, new_b - 0.04))
            clean_subs.append([round(s0, 2), round(s1, 2), txt])
        for j in range(1, len(clean_subs)):
            if clean_subs[j][0] < clean_subs[j - 1][1] + 0.02:
                mid = round((clean_subs[j - 1][1] + clean_subs[j][0]) * 0.5, 2)
                clean_subs[j - 1][1] = max(clean_subs[j - 1][0] + 0.25, mid - 0.02)
                clean_subs[j][0] = min(clean_subs[j][1] - 0.25, clean_subs[j - 1][1] + 0.04)
        seg["subs"] = clean_subs
    return True, f"[{a0:.2f},{b0:.2f}]->[{new_a:.2f},{new_b:.2f}] ({len(chosen)}w)"


def sanitize_vo_shots(seg: dict, scenes: list[dict], tv_dur: float) -> list[str]:
    notes = []
    if not scenes:
        return notes
    cleaned, used_spans = [], set()

    def add_clean(sc: dict, req_a: float, req_b: float) -> bool:
        sa = max(float(sc["start"]) + 0.12, req_a)
        sb = min(float(sc["end"]) - 0.12, req_b)
        if sb - sa >= 1.2:
            key = (round(sa, 1), round(sb, 1))
            if key not in used_spans:
                cleaned.append([round(sa, 2), round(sb, 2)])
                used_spans.add(key)
                return True
        return False

    for w in seg.get("shots", []):
        a, b = float(w[0]), float(w[1])
        a = max(0.5, min(a, tv_dur - 1.5))
        b = max(a + 1.0, min(b, tv_dur - 0.3))
        overlaps = [sc for sc in scenes if sc["end"] - 0.12 > a and sc["start"] + 0.12 < b]
        if not overlaps:
            continue
        if len(overlaps) == 1:
            if not add_clean(overlaps[0], a, b):
                add_clean(overlaps[0], overlaps[0]["start"] + 0.12, overlaps[0]["end"] - 0.12)
        else:
            added_any = False
            for sc in overlaps:
                if add_clean(sc, a, b):
                    added_any = True
            if not added_any:
                best = max(overlaps, key=lambda sc: min(b, sc["end"]) - max(a, sc["start"]))
                add_clean(best, best["start"] + 0.12, best["end"] - 0.12)
            notes.append(f"split cross-cut shot [{a:.1f},{b:.1f}]")

    zh_chars = len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", seg.get("text", "")))
    need_dur = max(2.8, zh_chars / 3.9 + float(seg.get("lead", 0.2)) + float(seg.get("tail", 0.3)) + 1.4)
    avail = sum(w[1] - w[0] for w in cleaned)
    if avail < need_dur:
        anchor = cleaned[-1][1] if cleaned else (seg["shots"][0][0] if seg.get("shots") else 90.0)
        cands = [sc for sc in scenes if (sc["end"] - sc["start"]) >= 2.1 and 60.0 <= sc["start"] <= tv_dur - 30.0]
        cands.sort(key=lambda sc: abs(((sc["start"] + sc["end"]) * 0.5) - anchor) + sc.get("speech", 0.5) * 18.0)
        for sc in cands:
            if avail >= need_dur:
                break
            sa = round(float(sc["start"]) + 0.14, 2)
            sb = round(min(float(sc["end"]) - 0.14, sa + 6.5), 2)
            if sb - sa < 1.5 or any(not (sb <= w[0] or sa >= w[1]) for w in cleaned):
                continue
            cleaned.append([sa, sb])
            avail += (sb - sa)
        notes.append(f"padded shots to {avail:.1f}s")
    if cleaned:
        seg["shots"] = cleaned
    return notes


def _longest_zh_overlap(a: str, b: str) -> str:
    ca = "".join(re.findall(r"[\u4e00-\u9fff]", a or ""))
    cb = "".join(re.findall(r"[\u4e00-\u9fff]", b or ""))
    if len(ca) < 6 or len(cb) < 6:
        return ""
    best = ""
    for n in range(min(len(ca), len(cb)), 5, -1):
        for i in range(0, len(cb) - n + 1):
            sub = cb[i: i + n]
            if sub in ca:
                return sub
    return best


def clean_vo_text(txt: str) -> str:
    return re.sub(r"\s+", "", txt.replace("、", "，").replace("“", "").replace("”", "").replace("「", "").replace("」", ""))


def validate_file(proj: dict, path: Path, targets_map: dict[int, dict], valid_bgms: set[str], do_fix: bool, do_align: bool) -> dict:
    sb = json.loads(path.read_text(encoding="utf-8-sig"))
    original = json.dumps(sb, ensure_ascii=False, sort_keys=True) if do_fix else None
    errors, warnings, fixes = [], [], []
    album = proj["album"]
    pdir = proj["project_dir"]

    ep = int(sb.get("episode", -1))
    cid = int(sb.get("case_id", -1))
    if ep not in targets_map:
        errors.append(f"episode {ep} not in targets file")
    else:
        exp = targets_map[ep]
        if cid != exp["case_id"]:
            errors.append(f"case_id mismatch: got {cid}, expected {exp['case_id']}")
        if sb.get("case_name") != exp["case_name"]:
            if do_fix:
                sb["case_name"] = exp["case_name"]
                fixes.append(f"case_name->{exp['case_name']}")
            else:
                errors.append(f"case_name mismatch: got {sb.get('case_name')}, expected {exp['case_name']}")

    if sb.get("album") != album:
        if do_fix:
            sb["album"] = album
        else:
            errors.append(f"album must be {album}")

    if sb.get("voice") != proj["voice"]:
        if do_fix:
            sb["voice"] = dict(proj["voice"])
            fixes.append("voice->project default")
        else:
            errors.append(f"voice mismatch: {sb.get('voice')}")

    segs = sb.get("segments") or []
    if len(segs) < 8:
        errors.append(f"too few segments: {len(segs)}")
    if segs and segs[0].get("type") != "vo":
        errors.append("segment[0] MUST be 'vo' (Chinese hook first)")
    elif segs:
        # 漫剧化 3 秒强钩子质检（非阻断提示，拦截平铺开场）
        h_txt = (segs[0].get("text") or "").strip()
        flat_starts = ("这一集", "今天我们", "今天来看", "故事发生在", "上集说到", "上一集说到", "话说", "大家好", "欢迎来到")
        if any(h_txt.startswith(p) for p in flat_starts):
            warnings.append(f"HOOK_FLAT: seg[0] 平铺开场 '{h_txt[:10]}'，建议改用漫剧强冲突/反差钩子")
        h_chars = len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", h_txt))
        if h_chars > 52:
            warnings.append(f"HOOK_SLOW: seg[0] 过长({h_chars}字 ≈ {h_chars/5.2:.1f}s)，建议压到 20~42 字让 8 秒内落第一刀")
    hb = str(sb.get("hook_banner") or "").strip()
    if hb and len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", hb)) > 14:
        warnings.append(f"HOOK_BANNER: '{hb}' 超过 14 字，易在顶部换行遮挡画面")

    bgms = sb.get("bgm") or []
    if not bgms:
        errors.append("missing bgm config")
    else:
        for b in bgms:
            if b.get("slug") not in valid_bgms:
                errors.append(f"invalid bgm slug: {b.get('slug')}")
            fi = int(b.get("from_seg", -1))
            if fi < 0 or fi >= len(segs):
                if do_fix:
                    b["from_seg"] = max(0, min(fi, len(segs) - 1))
                    fixes.append(f"bgm from_seg clamped->{b['from_seg']}")
                else:
                    errors.append(f"bgm from_seg out of range: {fi}")

    scenes_path = pdir / "shots" / f"tv{cid:02d}_scenes.json"
    scenes = json.loads(scenes_path.read_text(encoding="utf-8")) if scenes_path.is_file() else []
    tv_dur = max((float(s["end"]) for s in scenes), default=2900.0)
    if not scenes:
        errors.append(f"missing scenes index: {scenes_path.name}")
    from v5_media_review import check_piece, load_exclusions
    exclusions = load_exclusions(proj, cid)
    eligible_scenes = [
        scene for scene in scenes if not scene.get("black")
        and all(scene["start"] >= end or scene["end"] <= start for start, end, _ in exclusions)
    ] if exclusions else scenes

    has_title, vo_chars, orig_cnt, orig_dur = False, 0, 0, 0.0
    for i, seg in enumerate(segs):
        tp = seg.get("type")
        if tp == "vo":
            txt = seg.get("text", "")
            if not txt.strip():
                errors.append(f"seg[{i}] empty vo text")
            if do_fix:
                nt = clean_vo_text(txt)
                if nt != txt:
                    seg["text"] = nt
                    fixes.append(f"seg[{i}] cleaned punct")
                    txt = nt
            if "炸" in txt:
                warnings.append(f"seg[{i}] contains '炸'")
            if any(ch in txt for ch in ("、", "“", "”", "「", "」")):
                errors.append(f"seg[{i}] has forbidden punct")
            vo_chars += len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", txt))
            if seg.get("title_card"):
                has_title = True
            if not seg.get("shots"):
                errors.append(f"seg[{i}] missing shots")
            elif do_fix and scenes:
                notes = sanitize_vo_shots(seg, eligible_scenes, tv_dur)
                if notes:
                    fixes.append(f"seg[{i}]: " + "; ".join(notes))
        elif tp == "orig":
            orig_cnt += 1
            src = seg.get("src")
            if not src or len(src) != 2 or float(src[1]) <= float(src[0]):
                errors.append(f"seg[{i}] invalid orig src: {src}")
                continue
            if do_fix and do_align:
                ok, info = align_orig_segment(proj, cid, seg, tv_dur)
                if ok:
                    fixes.append(f"seg[{i}] orig {info}")
                else:
                    warnings.append(f"seg[{i}] orig align skipped: {info}")
            d = float(seg["src"][1]) - float(seg["src"][0])
            orig_dur += d
            if d < 1.2 or d > 13.5:
                warnings.append(f"seg[{i}] orig dur={d:.1f}s")
            if not seg.get("subs"):
                errors.append(f"seg[{i}] orig missing Chinese subs")
            else:
                orig_all_txt = ""
                for sub in seg["subs"]:
                    if do_fix:
                        sub[2] = clean_vo_text(str(sub[2]))
                    orig_all_txt += str(sub[2])
                if i > 0 and segs[i - 1].get("type") == "vo":
                    ov = _longest_zh_overlap(segs[i - 1].get("text", ""), orig_all_txt)
                    if len(ov) >= 6:
                        warnings.append(f"ORIG_ECHO: seg[{i-1}] VO 疑似提前剧透紧邻 seg[{i}] 原声原话 '{ov}'")
        else:
            errors.append(f"seg[{i}] unknown type: {tp}")
        if exclusions:
            windows = seg.get("shots", []) if tp == "vo" else [seg["src"]] if tp == "orig" else []
            for a, b in windows:
                try:
                    check_piece(float(a), float(b), exclusions, i)
                except ValueError as exc:
                    errors.append(str(exc))

    if not has_title and do_fix and len(segs) >= 4:
        for j in range(1, min(6, len(segs))):
            if segs[j]["type"] == "vo":
                segs[j]["title_card"] = True
                segs[j].setdefault("lead", 0.9)
                fixes.append(f"seg[{j}] added title_card")
                has_title = True
                break
    if not has_title:
        warnings.append("no title_card set")

    if segs and segs[-1]["type"] == "vo":
        if float(segs[-1].get("tail", 0.25)) < 1.0 and do_fix:
            segs[-1]["tail"] = 1.6
            fixes.append("last seg tail->1.6")
        if "sfx" not in segs[-1] and do_fix:
            segs[-1]["sfx"] = [["riser", "end-4.2", 0.20], ["hit", "end-1.6", 0.36]]
            fixes.append("last seg sfx added")

    est_vo_dur = vo_chars / 4.8 + sum(1 for s in segs if s["type"] == "vo") * 0.45
    est_total = est_vo_dur + orig_dur
    orig_share = orig_dur / max(1.0, est_total)
    if orig_cnt < 3:
        warnings.append(f"low orig_cnt={orig_cnt}")
    if est_total < 85 or est_total > 165:
        warnings.append(f"est_total={est_total:.0f}s (target 100-145s)")
    if orig_share < 0.16 or orig_share > 0.48:
        warnings.append(f"est orig_share={orig_share*100:.0f}% (target 22-40%)")

    if do_fix and not errors and json.dumps(sb, ensure_ascii=False, sort_keys=True) != original:
        path.write_text(json.dumps(sb, ensure_ascii=False, indent=1), encoding="utf-8")

    first_vo = (segs[0].get("text") or "").strip() if segs and segs[0].get("type") == "vo" else ""
    last_vo = (segs[-1].get("text") or "").strip() if segs and segs[-1].get("type") == "vo" else ""
    return {
        "file": path.name, "ep": ep, "case_id": cid, "case_name": sb.get("case_name"),
        "est_total": round(est_total, 1), "vo_chars": vo_chars, "orig_cnt": orig_cnt,
        "orig_dur": round(orig_dur, 1), "orig_share": round(orig_share * 100, 1),
        "first_vo": first_vo, "last_vo": last_vo, "hook_type": sb.get("hook_type", ""),
        "errors": errors, "warnings": warnings, "fixes_count": len(fixes),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", required=True)
    ap.add_argument("--files", nargs="*", default=[])
    ap.add_argument("--eps", nargs="*", type=int, default=[])
    ap.add_argument("--wave", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--no-align", action="store_true")
    ap.add_argument("--report", type=Path, help="Write machine-readable validation results")
    args = ap.parse_args()

    proj = v4_common.load_project(args.project_dir)
    sb_dir = proj["project_dir"] / "v4_storyboards"
    targets = v4_common.load_targets(proj)
    targets_map = {}
    for x in targets:
        cn = x.get("case_name")
        if not cn and "—" in x.get("title", ""):
            cn = x["title"].split("—")[1]
        targets_map[int(x["ep"])] = {"ep": int(x["ep"]), "case_id": int(x["case_id"]), "case_name": cn, "title": x["title"]}
    valid_bgms = {p.stem for p in proj["bgm_lib"].glob("*.mp3")}

    if args.files:
        paths = [Path(f) for f in args.files]
    elif args.eps:
        paths = [sb_dir / f"ep{e:03d}.json" for e in args.eps]
    elif args.wave:
        c0, c1 = v4_common.wave_case_range(proj, args.wave)
        eps = sorted(e for e, info in targets_map.items() if c0 <= info["case_id"] <= c1)
        paths = [sb_dir / f"ep{e:03d}.json" for e in eps if (sb_dir / f"ep{e:03d}.json").is_file()]
    elif args.all:
        paths = sorted(sb_dir.glob("ep*.json"))
    else:
        ap.error("Specify --files, --eps, --wave, or --all")

    failed = 0
    results = []
    for p in paths:
        if not p.is_file():
            print(f"[MISS] {p}")
            failed += 1
            continue
        try:
            r = validate_file(proj, p, targets_map, valid_bgms, do_fix=args.fix, do_align=not args.no_align)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            failed += 1
            print(f"[FAIL] {p.name}: {exc}", flush=True)
            results.append({"file": p.name, "errors": [str(exc)]})
            continue
        results.append(r)
        tag = "PASS" if not r["errors"] else "FAIL"
        if r["errors"]:
            failed += 1
        print(
            f"[{tag}] EP{r['ep']:03d} c{r['case_id']:02d} {r['case_name']} | "
            f"~{r['est_total']:.0f}s (VO {r['vo_chars']}字 / 原声 {r['orig_cnt']}段 {r['orig_dur']:.1f}s={r['orig_share']:.0f}%) | "
            f"fixes={r['fixes_count']} err={len(r['errors'])} warn={len(r['warnings'])}",
            flush=True,
        )
        for e in r["errors"]:
            print(f"   ERR: {e}", flush=True)
        for w in r["warnings"]:
            print(f"   WARN: {w}", flush=True)
    if len(results) >= 2:
        print("\n--- V5 跨集尾首咬合快查（检查上集尾钩 → 下集前3秒回应） ---", flush=True)
        for a, b in zip(results, results[1:]):
            if a.get("ep") is not None and b.get("ep") == a["ep"] + 1:
                tail_s = a["last_vo"][-26:] if a["last_vo"] else "(原声收尾)"
                head_s = b["first_vo"][:28] if b["first_vo"] else "(无VO)"
                print(f"  EP{a['ep']:03d}尾「…{tail_s}」 ==> EP{b['ep']:03d}首「{head_s}…」", flush=True)
    if args.report:
        args.report.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
