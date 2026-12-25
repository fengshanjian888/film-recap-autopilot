"""通用 V4 精品影视解说渲染引擎（跨项目复用版，支持任意全彩色海外剧/电影）。

核心特性：
1. 16:9 人像安全区满幅裁切（默认 CROP_Y_BIAS=0.30），lanczos 放大至 1280x720@25fps + 轻锐化 + 轻对比提亮 + 交替 1.045x Ken Burns。
2. 免费 Fish Audio s3-pro-free（解说小帅音色）段落级合成 + SHA-1 缓存 + 礼貌限速与 429 指数退避。
3. 原声戏眼整段保留，去嘶声/高低通/压缩 + 100ms/150ms 羽化，原声下 BGM 自动归零防冲突。
4. 3 线程并行切片 + 二遍线性 loudnorm (-16 LUFS, TP=-2.8, LRA=9) + Whisper 词级双色 ASS 字幕（自动去段首省略号）。

用法：
  python v4_build.py --project-dir <PROJ> --storyboard v4_storyboards/ep001.json [--force-tts]
"""
from __future__ import annotations

import argparse
import hashlib
from http.client import HTTPException
from ipaddress import IPv4Address
import json
import math
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import time
from uuid import uuid4
import urllib.error
import urllib.request
import wave
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait as wait_futures
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_common  # noqa: E402
from v5_media_review import check_piece, load_exclusions
import v4_region_filters  # noqa: E402
from v5_render_receipt import add_receipt, caption_runtime_paths, input_context, media_identity, observe_assets, save_manifest

FPS = 25
W, H = 1280, 720
SR = 48000
MAX_VO_SHOT = 3.3
MIN_VO_SHOT = 1.3

VO_FX = ("highpass=f=75,equalizer=f=230:t=q:w=1.0:g=-2.5,equalizer=f=4200:t=q:w=1.3:g=3,"
         "acompressor=threshold=-21dB:ratio=2.6:attack=6:release=160:makeup=1.5")

_WHISPER = None


def run(cmd, check=True, timeout: float | None = 300.0):
    args = [str(c) for c in cmd]
    try:
        r = subprocess.run(
            args, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"cmd timed out after {timeout}s: {' '.join(args)[:300]}") from exc
    if check and r.returncode != 0:
        raise RuntimeError(f"cmd failed: {' '.join(args)[:300]}\n{r.stderr[-1500:]}")
    return r


def read_wav(p: Path) -> np.ndarray:
    with wave.open(str(p), "rb") as wf:
        ch, n = wf.getnchannels(), wf.getnframes()
        a = np.frombuffer(wf.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    return a


def write_wav(p: Path, a: np.ndarray, ch: int = 1) -> None:
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())


def to_wav48(src: Path, dst: Path, af: str | None = None) -> None:
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", src]
    if af:
        cmd += ["-af", af]
    cmd += ["-ac", "1", "-ar", SR, "-c:a", "pcm_s16le", dst]
    run(cmd)


def rms_db(a: np.ndarray) -> float:
    return 20 * math.log10(float(np.sqrt(np.mean(a ** 2) + 1e-12)))


def fade(a: np.ndarray, fin: float = 0.03, fout: float = 0.05) -> np.ndarray:
    a = a.copy()
    ni, no = min(len(a) // 3, int(fin * SR)), min(len(a) // 3, int(fout * SR))
    if ni > 0:
        a[:ni] *= np.linspace(0, 1, ni, dtype=np.float32)
    if no > 0:
        a[-no:] *= np.linspace(1, 0, no, dtype=np.float32)
    return a


def fish_key(secrets_env: Path) -> str:
    """Safely parse FISH_AUDIO_API_KEY or FISH_API_KEY from .env (ignoring comments) or os.environ."""
    val = v4_common.resolve_fish_api_key(secrets_env)
    if val:
        return val
    raise RuntimeError(f"Missing valid FISH_AUDIO_API_KEY / FISH_API_KEY in {secrets_env} or environment")


FISH_OUTAGE_EXIT = 75


class FishTtsUnavailable(RuntimeError):
    """The batch's TTS transport, rate limit or provider remained unavailable."""


class FishTtsFatal(RuntimeError):
    """A credential, billing or permission error requiring intervention."""


def fish_outage_status(status: int, curl_exit: int = 0) -> bool:
    return (status == 429 or 500 <= status < 600
            or status == 0 and curl_exit in {5, 6, 7, 28, 35, 52, 55, 56, 60, 92, 97})


def tts_fish(text: str, out_mp3: Path, voice: dict, secrets_env: Path, proxy: str) -> None:
    payload = {
        "text": text,
        "format": "mp3",
        "mp3_bitrate": 192,
        "normalize": True,
        "reference_id": voice["reference_id"],
        "prosody": {"speed": float(voice.get("speed", 1.05)), "volume": 0},
        "temperature": float(voice.get("temperature", 0.7)),
        "top_p": float(voice.get("top_p", 0.7)),
    }
    raw_body = json.dumps(payload).encode("utf-8")
    key = fish_key(secrets_env)
    model_hdr = voice.get("model", "s3-pro-free")
    req = urllib.request.Request(
        "https://api.fish.audio/v1/tts",
        data=raw_body,
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "model": model_hdr,
        },
    )
    ssl_ctx = ssl.create_default_context()
    ssl_ctx.options |= getattr(ssl, "OP_IGNORE_UNEXPECTED_EOF", 0)
    handlers = [urllib.request.HTTPSHandler(context=ssl_ctx)]
    if proxy:
        handlers.insert(0, urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    op = urllib.request.build_opener(*handlers)
    route = os.environ.get("V5_FISH_CONNECT_IP")
    connect_to = f"api.fish.audio:443:{IPv4Address(route)}:443" if route else None
    last = None
    outage_only = True
    for att in range(12):
        try:
            if connect_to or att % 2 == 1:
                # Alternate curl.exe and urllib on transient proxy SSL drops
                tmp_body = out_mp3.with_name(f".{out_mp3.stem}.{uuid4().hex}.req.json")
                tmp_dl = out_mp3.with_name(f".{out_mp3.stem}.{uuid4().hex}.part")
                tmp_body.write_bytes(raw_body)
                cmd = [
                    "curl.exe", "-sS", "-X", "POST", "--http1.1", "--tlsv1.2",
                    "--connect-timeout", "20", "--max-time", "90",
                    "-H", f"Authorization: Bearer {key}",
                    "-H", "Content-Type: application/json",
                    "-H", f"model: {model_hdr}",
                    "--data-binary", f"@{tmp_body}",
                    "-o", str(tmp_dl), "-w", "%{http_code}",
                    "https://api.fish.audio/v1/tts",
                ]
                if proxy:
                    cmd[1:1] = ["-x", proxy]
                if connect_to:
                    cmd[1:1] = ["--connect-to", connect_to]
                try:
                    rc = subprocess.run(
                        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=110
                    )
                except subprocess.TimeoutExpired as exc:
                    tmp_dl.unlink(missing_ok=True)
                    outage_only &= True
                    last = f"curl timed out after {exc.timeout}s"
                    delay = min(20, 3 * (att + 1))
                    if att < 11:
                        time.sleep(delay)
                    continue
                finally:
                    tmp_body.unlink(missing_ok=True)
                code = int((rc.stdout or "0").strip() or 0)
                if rc.returncode == 0 and code == 200 and tmp_dl.is_file() and tmp_dl.stat().st_size >= 500:
                    os.replace(tmp_dl, out_mp3)
                    time.sleep(0.35)
                    return
                tmp_dl.unlink(missing_ok=True)
                if code in (401, 402, 403):
                    raise FishTtsFatal(f"Fish TTS fatal HTTP {code}")
                outage_only &= fish_outage_status(code, rc.returncode)
                last = f"curl rc={rc.returncode} http={code} err={rc.stderr.strip()[:120]}"
                delay = min(45, 4 * (2 ** att)) if code == 429 else min(20, 3 * (att + 1))
                if att < 11:
                    time.sleep(delay)
                continue
            with op.open(req, timeout=90) as r:
                data = r.read()
                if len(data) < 500:
                    raise RuntimeError(f"Fish returned tiny payload: {len(data)} bytes")
                tmp_dl = out_mp3.with_name(f".{out_mp3.stem}.{uuid4().hex}.part")
                try:
                    tmp_dl.write_bytes(data)
                    os.replace(tmp_dl, out_mp3)
                finally:
                    tmp_dl.unlink(missing_ok=True)
            time.sleep(0.35)
            return
        except FishTtsFatal:
            raise
        except urllib.error.HTTPError as e:
            body = e.read()[:250]
            last = f"HTTP {e.code}: {body!r}"
            if e.code in (401, 402, 403):
                raise FishTtsFatal(f"Fish TTS fatal {last}") from e
            outage_only &= fish_outage_status(e.code)
            delay = min(45, 4 * (2 ** att)) if e.code == 429 else min(20, 3 * (att + 1))
        except Exception as e:  # noqa: BLE001
            reason = e.reason if isinstance(e, urllib.error.URLError) else e
            outage_only &= isinstance(reason, (
                ssl.SSLError, TimeoutError, ConnectionError, socket.gaierror, HTTPException,
            ))
            last = str(e)
            delay = min(20, 3 * (att + 1))
        if att < 11:
            time.sleep(delay)
    error_type = FishTtsUnavailable if outage_only else RuntimeError
    raise error_type(f"Fish TTS failed: {last}")


def voice_cache_path(project_dir: Path, text: str, voice: dict) -> Path:
    key = hashlib.sha1(json.dumps([text, voice], ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
    return project_dir / "voice-cache-v4" / f"{key}.wav"


def tts_worker_count() -> int:
    """Return bounded TTS prefetch concurrency from RECAP_TTS_WORKERS (default 2, capped at 3)."""
    raw = os.environ.get("RECAP_TTS_WORKERS", "2").strip()
    try:
        val = int(raw)
    except ValueError:
        val = 2
    return max(1, min(3, val))


def synth(text: str, voice: dict, proj: dict, force: bool = False, *,
          cached_tts_only: bool = False) -> tuple[Path, float]:
    wav = voice_cache_path(proj["project_dir"], text, voice)
    if force or not wav.is_file():
        if cached_tts_only:
            raise FishTtsUnavailable("本批配音服务暂不可用，等待补齐未缓存的配音")
        wav.parent.mkdir(exist_ok=True)
        mp3 = wav.with_suffix(".mp3")
        if voice.get("engine", "fish") != "fish":
            raise ValueError(f"Unsupported TTS engine in V4 kit: {voice.get('engine')}")
        tag = uuid4().hex
        tmp_mp3 = mp3.with_name(f".{mp3.stem}.{tag}.tmp.mp3")
        tmp_wav = wav.with_name(f".{wav.stem}.{tag}.tmp.wav")
        try:
            tts_fish(text, tmp_mp3, voice, proj["secrets_env"], proj["proxy"])
            os.replace(tmp_mp3, mp3)
            trim = ("silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.03,areverse,"
                    "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.06,areverse")
            to_wav48(mp3, tmp_wav, trim)
            os.replace(tmp_wav, wav)
        finally:
            tmp_mp3.unlink(missing_ok=True)
            tmp_wav.unlink(missing_ok=True)
    a = read_wav(wav)
    return wav, len(a) / SR


def prefetch_vo_tts(segments: list[dict], voice: dict, proj: dict, force_tts: bool = False, *,
                    cached_tts_only: bool = False) -> set[Path]:
    """Concurrently prefetch unique uncached VO TTS items (default 2 workers, capped at 3)."""
    pdir = proj["project_dir"]
    seen: set[Path] = set()
    todo: list[tuple[Path, str]] = []
    for seg in segments:
        if seg.get("type") != "vo":
            continue
        text = seg["text"]
        wav = voice_cache_path(pdir, text, voice)
        if wav in seen:
            continue
        seen.add(wav)
        if force_tts or not wav.is_file():
            todo.append((wav, text))

    workers = tts_worker_count()
    if cached_tts_only or workers <= 1 or len(todo) <= 1:
        return set()

    done_paths: set[Path] = set()
    pool = ThreadPoolExecutor(max_workers=min(workers, len(todo)))
    pending = {pool.submit(synth, text, voice, proj, force_tts, cached_tts_only=False): wav for wav, text in todo}
    try:
        while pending:
            finished, _ = wait_futures(pending.keys(), return_when=FIRST_COMPLETED)
            for fut in finished:
                wav = pending.pop(fut)
                fut.result()  # re-raises exact original error (FishTtsFatal / FishTtsUnavailable / etc.)
                done_paths.add(wav)
    except BaseException:
        for rem in pending:
            rem.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    return done_paths


def whisper_chars(wav: Path, proj: dict) -> list[tuple[float, float]]:
    global _WHISPER
    if _WHISPER is None:
        if proj["asr_pkg"].is_dir() and str(proj["asr_pkg"]) not in sys.path:
            sys.path.insert(0, str(proj["asr_pkg"]))
        v4_common.register_cuda_dlls(proj.get("shared_root"), proj.get("project_dir"))
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        from faster_whisper import WhisperModel
        _WHISPER = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=3,
                                download_root=str(proj["whisper_dir"]), local_files_only=True)
    a16 = read_wav(wav)[:: SR // 16000] if SR % 16000 == 0 else read_wav(wav)
    segs, _ = _WHISPER.transcribe(a16.astype(np.float32), language="zh", word_timestamps=True, beam_size=2)
    chars = []
    for s in segs:
        for w in (s.words or []):
            cs = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", w.word)
            if not cs:
                continue
            step = (w.end - w.start) / len(cs)
            for i in range(len(cs)):
                chars.append((w.start + i * step, w.start + (i + 1) * step))
    return chars


def cached_whisper_chars(wav: Path, proj: dict) -> list[tuple[float, float]]:
    """Reuse alignment only for the same filtered audio and local model."""
    model = proj["whisper_dir"] / "models--Systran--faster-whisper-small"
    try:
        revision = (model / "refs" / "main").read_text(encoding="ascii").strip()
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("invalid local Whisper revision")
        weights = (model / "snapshots" / revision / "model.bin").stat()
        backend = proj["asr_pkg"]
        packages = sorted(
            p.name for pattern in ("faster_whisper-*.dist-info", "ctranslate2-*.dist-info")
            for p in backend.glob(pattern)
        )
        with wav.open("rb") as file:
            audio_hash = hashlib.file_digest(file, "sha256").hexdigest()
    except (OSError, ValueError):
        return whisper_chars(wav, proj)
    if len(packages) < 2:
        return whisper_chars(wav, proj)

    settings = ("vo-zh-small-int8-beam2-v1", SR, revision, weights.st_size,
                weights.st_mtime_ns, str(backend.resolve()), packages, audio_hash)
    key = hashlib.sha256(json.dumps(settings).encode("utf-8")).hexdigest()
    cache = proj["project_dir"] / "voice-cache-v4" / "char-timings" / f"{key}.json"
    try:
        entries = json.loads(cache.read_text(encoding="utf-8"))
        if isinstance(entries, list) and entries:
            times = [(float(start), float(end)) for start, end in entries]
            if all(math.isfinite(start) and math.isfinite(end) and 0 <= start <= end for start, end in times):
                return times
    except (OSError, ValueError, TypeError):
        pass

    times = whisper_chars(wav, proj)
    if times:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".vo-timing-", dir=cache.parent) as td:
                staged = Path(td) / cache.name
                staged.write_text(json.dumps(times), encoding="utf-8")
                staged.replace(cache)
        except OSError as exc:
            print(f"[VO CACHE] 无法保存词级时间，继续渲染：{exc}", flush=True)
    return times


_DANGLING_TAIL = set("的得地了着过在把被给向往从跟和与或而却但也又都就还才已正要让使令对将这那每各其")
_BREAK_BEFORE = (
    "却", "但", "可", "竟", "竟然", "直接", "瞬间", "赶紧", "悄悄", "顺手",
    "准备", "决定", "以为", "发现", "结果", "原来", "谁知", "哪料", "偏偏", "甚至", "只能", "只好",
)


def _smart_split_long(core: str, maxc: int = 18) -> list[str]:
    if len(core) <= maxc:
        return [core]
    n = math.ceil(len(core) / maxc)
    target = round(len(core) / n)
    lo = max(5, len(core) - (n - 1) * maxc)
    hi = min(maxc, len(core) - 4)
    if lo > hi:
        lo, hi = 4, min(maxc, len(core) - 1)
    best_i = min(max(target, lo), hi)
    best_score = -10**9
    for i in range(lo, hi + 1):
        score = -abs(i - target) * 2.0
        left_ch = core[i - 1]
        right_str = core[i:]
        if left_ch in _DANGLING_TAIL:
            score -= 25.0
        if i >= 2 and core[i - 2:i] in ("老爸", "老妈", "姐姐", "姐夫", "男友", "女友", "朋友", "老板", "教授", "女儿", "儿子", "爸爸", "妈妈"):
            score += 6.0
        if i + 1 < len(core) and core[i - 1:i + 1] in ("老爸", "老妈", "姐姐", "姐夫", "男友", "女友", "朋友", "老板", "教授", "女儿", "儿子", "爸爸", "妈妈", "吉吉", "吉特", "拉塞", "塞尔", "安妮", "约翰", "托比"):
            score -= 30.0
        if any(right_str.startswith(tok) for tok in _BREAK_BEFORE):
            score += 12.0
        if score > best_score:
            best_score = score
            best_i = i
    return [core[:best_i]] + _smart_split_long(core[best_i:], maxc)


def split_clauses(text: str, maxc: int = 18) -> list[str]:
    parts = re.split(r"(?<=[，。！？；：,!?;])", text.replace("「", "").replace("」", ""))
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        end_sent = p[-1] in "。！？!?"
        core = p.lstrip("….").rstrip("，。；：,;")
        if not core:
            continue
        if len(core) <= maxc:
            out.append([core, end_sent])
        else:
            chunks = _smart_split_long(core, maxc)
            out += [[c, False] for c in chunks[:-1]] + [[chunks[-1], end_sent]]
    merged = []
    i = 0
    while i < len(out):
        c, es = out[i]
        if len(c) <= 3 and not es and i + 1 < len(out) and len(c) + 1 + len(out[i + 1][0]) <= maxc:
            out[i + 1][0] = c + "\u3000" + out[i + 1][0]
        elif len(c) <= 3 and merged and not merged[-1][1] and len(merged[-1][0]) + 1 + len(c) <= maxc:
            merged[-1][0] += "\u3000" + c
            merged[-1][1] = es
        else:
            merged.append([c, es])
        i += 1
    return [m[0] for m in merged]


def clause_times(text: str, dur: float, chars: list[tuple[float, float]]) -> list[tuple[str, float, float]]:
    clauses = split_clauses(text)
    counts = [len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", c)) or 1 for c in clauses]
    total = sum(counts)
    res, acc = [], 0
    for c, n in zip(clauses, counts):
        f0, f1 = acc / total, (acc + n) / total
        acc += n
        if chars and len(chars) >= max(4, total * 0.6):
            i0 = min(len(chars) - 1, int(round(f0 * len(chars))))
            i1 = min(len(chars) - 1, max(i0, int(round(f1 * len(chars))) - 1))
            t0, t1 = chars[i0][0], chars[i1][1]
        else:
            t0, t1 = f0 * dur, f1 * dur
        res.append((c, t0, t1))
    fixed = []
    prev_end = 0.0
    for i, (c, t0, t1) in enumerate(res):
        nxt = res[i + 1][1] if i + 1 < len(res) else dur
        s = max(prev_end, t0 - 0.03)
        e = max(t1 + 0.05, min(nxt - 0.02, t1 + 0.35))
        e = min(e, nxt) if i + 1 < len(res) else e
        fixed.append((c, s, max(s + 0.3, e)))
        prev_end = max(s + 0.3, e)
    return fixed


def synth_sfx(kind: str) -> np.ndarray:
    rng = np.random.default_rng(7 + len(kind))
    if kind == "whoosh":
        n = int(0.55 * SR)
        noise = rng.standard_normal(n).astype(np.float32)
        t = np.linspace(0, 1, n, dtype=np.float32)
        env = np.abs(np.sin(np.pi * t)) ** 1.6
        out = np.zeros(n, dtype=np.float32)
        for k, win in enumerate((64, 32, 16, 8, 16, 32)):
            seg = slice(k * n // 6, (k + 1) * n // 6)
            kern = np.ones(win, dtype=np.float32) / win
            out[seg] = np.convolve(noise, kern, mode="same")[seg]
        return (out * env * 0.55).astype(np.float32)
    if kind == "hit":
        n = int(1.3 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        f = 70 * np.exp(-t * 2.2) + 32
        ph = 2 * np.pi * np.cumsum(f) / SR
        body = np.sin(ph) * np.exp(-t * 3.2)
        click = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 60) * 0.25
        return ((body + click) * 0.8).astype(np.float32)
    if kind == "riser":
        n = int(1.6 * SR)
        t = np.linspace(0, 1, n, dtype=np.float32)
        noise = rng.standard_normal(n).astype(np.float32)
        kern = np.ones(12, dtype=np.float32) / 12
        noise = np.convolve(noise, kern, mode="same")
        tone = np.sin(2 * np.pi * np.cumsum(220 + 660 * t ** 2) / SR)
        return ((noise * 0.35 + tone * 0.18) * t ** 2.2 * 0.7).astype(np.float32)
    if kind == "sting":
        h = synth_sfx("hit")
        r = synth_sfx("riser")[::-1] * 0.5
        out = np.zeros(len(h) + int(0.2 * SR), dtype=np.float32)
        out[: len(r)] += r[: len(out)]
        out[int(0.2 * SR): int(0.2 * SR) + len(h)] += h
        return out
    raise ValueError(kind)


def bgm_track(bgm_lib: Path, slug: str, n: int) -> np.ndarray:
    (bgm_lib / "_norm48k").mkdir(exist_ok=True)
    norm = bgm_lib / "_norm48k" / f"{slug}_v4_mono48k.wav"
    if not norm.is_file():
        to_wav48(bgm_lib / f"{slug}.mp3", norm,
                 "highpass=f=45,lowpass=f=12000,equalizer=f=2000:t=q:w=1.2:g=-4,equalizer=f=3500:t=q:w=1.4:g=-3,loudnorm=I=-18:TP=-2:LRA=7")
    a = read_wav(norm)
    if len(a) < n:
        a = np.tile(a, math.ceil(n / len(a)))
    return a[:n]


def smooth_bgm_gain(gain: np.ndarray, window: int) -> np.ndarray:
    """Average a gain envelope with the original zero padding and frame offset."""
    left_padding = window // 2
    end = left_padding + gain.size
    cumulative = np.zeros(gain.size + window, dtype=np.float64)
    np.cumsum(gain, dtype=np.float64, out=cumulative[left_padding + 1 : end + 1])
    cumulative[end + 1 :] = cumulative[end]
    result = np.empty_like(gain)
    np.subtract(cumulative[window:], cumulative[:-window], out=result)
    result /= window
    return result


def refine_bound(a_src: np.ndarray, t: float, span: float = 0.22) -> float:
    w = int(0.02 * SR)
    lo, hi = int(max(0.0, t - span) * SR), int((t + span) * SR)
    seg = a_src[lo:hi]
    if len(seg) < w * 3:
        return t
    e = np.convolve(seg ** 2, np.ones(w, np.float32) / w, mode="valid")
    idx = np.arange(len(e))
    center = int((t * SR) - lo)
    cost = e / (e.max() + 1e-12) + 0.15 * np.abs(idx - center) / (span * SR)
    k = int(np.argmin(cost))
    return (lo + k + w / 2) / SR


def clean_orig(src_mp4: Path, a: float, b: float, out_wav: Path) -> np.ndarray:
    af = ("highpass=f=90,lowpass=f=7800,afftdn=nf=-30:tn=1,"
          "acompressor=threshold=-26dB:ratio=3.5:attack=4:release=140:makeup=2,"
          "equalizer=f=2800:t=q:w=1.4:g=2")
    run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", src_mp4, "-vn", "-af", af,
         "-ac", "1", "-ar", SR, "-c:a", "pcm_s16le", out_wav])
    return read_wav(out_wav)


def load_scenes(pdir: Path, cid: int) -> list[dict]:
    p = pdir / "shots" / f"tv{cid:02d}_scenes.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else []


def snap_window(a: float, b: float, scenes: list[dict]) -> tuple[float, float]:
    for s in scenes:
        if s["start"] - 0.05 <= a < s["end"]:
            return max(a, s["start"] + 0.08), min(b, s["end"] - 0.08)
    return a, b


def plan_vo_pieces(windows: list[list[float]], dur: float, scenes: list[dict]) -> list[tuple[float, float]]:
    wins = []
    for w in windows:
        a, b = snap_window(float(w[0]), float(w[1]), scenes)
        if b - a >= 0.6:
            wins.append([a, b])
    if not wins:
        raise ValueError("VO 段没有可用镜头窗口")
    pieces, remaining = [], dur
    cursor = [w[0] for w in wins]
    rounds = 0
    while remaining > 1e-3 and rounds < 6:
        progressed = False
        for i, (a, b) in enumerate(wins):
            if remaining <= 1e-3:
                break
            avail = b - cursor[i]
            if avail < MIN_VO_SHOT * 0.8:
                continue
            take = min(avail, MAX_VO_SHOT if rounds == 0 else avail, remaining)
            if 0 < remaining - take < MIN_VO_SHOT:
                take = min(avail, remaining)
            pieces.append((cursor[i], take))
            cursor[i] += take
            remaining -= take
            progressed = True
        rounds += 1
        if not progressed:
            break
    if remaining > 1e-3:
        s, d = pieces[-1]
        pieces[-1] = (s, d + remaining)
    return pieces


def probe_video_dims(src: Path) -> tuple[int, int, int, int]:
    """返回 (raw_w, raw_h, disp_w, disp_h)，供 delogo 原坐标与 SAR 裁切分别使用。"""
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,sample_aspect_ratio", "-of", "json", src])
    st = json.loads(r.stdout)["streams"][0]
    raw_w, raw_h = int(st["width"]), int(st["height"])
    disp_w, disp_h = raw_w, raw_h
    sar = st.get("sample_aspect_ratio") or "1:1"
    if ":" in sar and sar not in ("0:1", "1:1", "N/A"):
        num, den = sar.split(":")
        if int(num) > 0 and int(den) > 0:
            disp_w = int(round(raw_w * int(num) / int(den)))
    return raw_w, raw_h, disp_w, disp_h


def probe_video_fps(src: Path) -> float:
    """返回原片原生帧率；无法解析时按 FPS 处理（不改变现有行为）。"""
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate", "-of", "json", src])
    try:
        num, den = json.loads(r.stdout)["streams"][0]["r_frame_rate"].split("/")
        val = float(num) / float(den) if float(den) else 0.0
    except (KeyError, ValueError, ZeroDivisionError, TypeError):
        return float(FPS)
    return val if val > 0 else float(FPS)


def fps_convert_filter(src_fps: float) -> str:
    """把原片帧率对齐到 FPS 的滤镜。

    背景：原片为 24fps 而成片固定 25fps 时，`fps=25` 会**复制**帧。复制的帧
    与其相邻帧之间产生一次巨大的画面跳变，`scdet`（320px 小图、阈值 3）会把
    它当成场景切换，分数轻松超过质检阈值 5.5，于是同一条连续镜头被误判成
    "藏切"。实测：同一段 3.24s 素材，24fps 直出 0 藏切，经 fps=25 后出现
    6.6 / 11.8 两个假藏切。

    修法：改用 `minterpolate` 做**帧间插值**，生成真实的中间帧而不是复制帧，
    帧率仍对齐到 25fps，输出规格不变，但不再制造假切换。
    """
    if abs(src_fps - FPS) < 0.01:
        return f"fps={FPS}"
    return (f"minterpolate=fps={FPS}:mi_mode=blend:mc_mode=aobmc:"
            f"me_mode=bidir:vsbmc=1")


def probe_video_wh(src: Path) -> tuple[int, int]:
    _, _, disp_w, disp_h = probe_video_dims(src)
    return disp_w, disp_h


def vf_for(
    kb: str | None,
    dur: float,
    src_w: int,
    src_h: int,
    crop_y_bias: float = 0.30,
    crop_edge_pct: float = 0.0,
    cleanup_vfs: list[str] | None = None,
    src_fps: float = FPS,
) -> str:
    aspect = src_w / max(1, src_h)
    filters = [fps_convert_filter(src_fps)]
    if cleanup_vfs:
        # 硬字幕/台标擦除在原片解码像素坐标下执行（SAR 缩放前），确保与 RapidOCR 框坐标 1:1 吻合
        filters.extend(cleanup_vfs)
    filters.extend(["scale=trunc(iw*sar/2)*2:ih:flags=lanczos", "setsar=1"])
    if crop_edge_pct > 0.0:
        keep = max(0.80, 1.0 - 2.0 * crop_edge_pct)
        filters.append(f"crop=iw*{keep:.4f}:ih*{keep:.4f}:iw*{crop_edge_pct:.4f}:ih*{crop_edge_pct:.4f}")
    if aspect < 1.72:
        # 4:3 等偏方画幅：按人像安全区（默认偏上 0.30）裁为 16:9
        filters.append(f"crop=iw:iw*9/16:0:(ih-iw*9/16)*{crop_y_bias}")
    elif aspect > 1.83:
        # 2.35/2.39 宽银幕电影：居中裁为 16:9 满幅
        filters.append("crop=ih*16/9:ih:(iw-ih*16/9)/2:0")
    # 原生 16:9 直接无裁切缩放到 1280x720
    filters.append(f"scale={W}:{H}:flags=lanczos")
    if src_h < 720:
        filters.append("unsharp=5:5:0.55:5:5:0")
        filters.append("eq=contrast=1.06:brightness=0.012")
    else:
        filters.append("unsharp=3:3:0.30:3:3:0")
    base = ",".join(filters)
    if kb in ("in", "out"):
        z0, z1 = (1.0, 1.045) if kb == "in" else (1.045, 1.0)
        zexpr = f"clip({z0}+({z1}-{z0})*t/{max(dur, 0.5):.3f},1,1.045)"
        base += (f",scale=w='trunc({W}*({zexpr})/2)*2':h='trunc({H}*({zexpr})/2)*2':eval=frame:flags=bicubic,"
                 f"crop={W}:{H}:(iw-{W})/2:(ih-{H})/2")
    return base + ",format=yuv420p"


def piece_recipe(src, start, nframes, kb, src_w, src_h, crop_y_bias, crop_edge_pct, cleanup_vfs, src_fps=FPS):
    vf = vf_for(kb, nframes / FPS, src_w, src_h, crop_y_bias, crop_edge_pct, cleanup_vfs, src_fps)
    return ["ffmpeg", "-filter_threads", "2", "-v", "error", "-y", "-threads", "2", "-ss", f"{start:.3f}", "-i", src,
            "-frames:v", nframes, "-an", "-vf", vf, "-r", FPS, "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p"]


def cut_inputs(src: Path) -> dict | None:
    executable = shutil.which("ffmpeg")
    encoder = Path(executable).resolve() if executable else None
    source_id = media_identity(src)
    encoder_id = media_identity(encoder) if encoder else None
    if source_id is None or encoder_id is None:
        return None
    return {"source": str(src.resolve()), "source_id": source_id, "ffmpeg": str(encoder), "ffmpeg_id": encoder_id}


def cached_cuts(previous_work: Path | None, inputs: dict | None) -> dict:
    if previous_work is None or inputs is None:
        return {}
    try:
        manifest = json.loads((previous_work / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    receipt = manifest.get("cut_cache") if isinstance(manifest, dict) else None
    if (not isinstance(receipt, dict) or receipt.get("version") != 1 or receipt.get("inputs") != inputs
            or not isinstance(receipt.get("files"), dict)):
        return {}
    return receipt["files"]


def copy_cached_cut(previous_work: Path, record: dict, output: Path) -> bool:
    if not isinstance(record, dict):
        return False
    name = record.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"c[0-9]{3,}\.mp4", name):
        return False
    source = previous_work / name
    identity = media_identity(source)
    if source.is_symlink() or identity is None or record.get("stat") != identity:
        return False
    try:
        shutil.copyfile(source, output)
    except OSError:
        return False
    return media_identity(source) == identity


def ass_time(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def write_ass(path: Path, cues: list[dict], album: str, ep: int, case_name: str, title_at: float | None, hook_banner: str = "") -> None:
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
ScaledBorderAndShadow: yes
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: VO,Microsoft YaHei,50,&H00FFFFFF,&H000000FF,&H00101010,&H96000000,-1,0,0,0,100,100,1,0,1,3.2,1.4,2,60,60,44,1
Style: ORIG,Microsoft YaHei,48,&H0074DCFF,&H000000FF,&H00101010,&H96000000,-1,0,0,0,100,100,1,0,1,3.2,1.4,2,60,60,44,1
Style: HOOK,Microsoft YaHei,46,&H003CE6FF,&H000000FF,&H000D0D1A,&HA0000000,-1,0,0,0,100,100,2,0,1,3.6,1.6,8,80,80,34,1
Style: TITLE,Microsoft YaHei,96,&H00FFFFFF,&H000000FF,&H00101010,&H78000000,-1,0,0,0,100,100,8,0,1,4,2,5,40,40,40,1
Style: SUBT,Microsoft YaHei,38,&H00C8E6FF,&H000000FF,&H00101010,&H78000000,-1,0,0,0,100,100,4,0,1,2.6,1.2,5,40,40,40,1
Style: BADGE,Microsoft YaHei,26,&H50FFFFFF,&H000000FF,&H78000000,&H00000000,-1,0,0,0,100,100,2,0,1,1.6,0,7,28,28,22,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [head]
    end_all = max(c["end"] for c in cues) if cues else 10
    lines.append(f"Dialogue: 0,{ass_time(0)},{ass_time(end_all + 2)},BADGE,,0,0,0,,《{album}》第{ep}集\n")
    hb = (hook_banner or "").strip()
    if hb:
        lines.append(f"Dialogue: 2,{ass_time(0.05)},{ass_time(3.25)},HOOK,,0,0,0,,{{\\fad(160,280)}}{hb}\n")
    if title_at is not None:
        t0, t1 = title_at, title_at + 2.6
        lines.append(f"Dialogue: 2,{ass_time(t0)},{ass_time(t1)},TITLE,,0,0,0,,{{\\fad(300,400)\\pos(640,318)}}{case_name}\n")
        lines.append(f"Dialogue: 2,{ass_time(t0 + 0.15)},{ass_time(t1)},SUBT,,0,0,0,,{{\\fad(350,400)\\pos(640,400)}}{album} · 第{ep}集\n")
    for c in cues:
        style = "ORIG" if c["kind"] == "orig" else "VO"
        lines.append(f"Dialogue: 1,{ass_time(c['start'])},{ass_time(c['end'])},{style},,0,0,0,,{c['text']}\n")
    path.write_text("".join(lines), encoding="utf-8-sig")


def build(proj: dict, sb_path: Path, force_tts: bool = False, *, cached_tts_only: bool = False,
          reuse_cuts_from: Path | None = None) -> dict:
    pdir = proj["project_dir"]
    out_root = proj["out_dir"]
    bgm_lib = proj["bgm_lib"]
    crop_y_bias = proj["crop_y_bias"]
    crop_edge_pct = proj.get("crop_edge_pct", 0.0)

    board_bytes = sb_path.read_bytes()
    sb = json.loads(board_bytes.decode("utf-8"))
    cid, ep, album, case_name = int(sb["case_id"]), int(sb["episode"]), sb.get("album", proj["album"]), sb["case_name"]
    voice = sb.get("voice", proj["voice"])
    if cached_tts_only and any(
        seg["type"] == "vo" and (force_tts or not voice_cache_path(pdir, seg["text"], voice).is_file())
        for seg in sb["segments"]
    ):
        raise FishTtsUnavailable("本批配音服务暂不可用，等待补齐未缓存的配音")
    src = pdir / "_tv_cache" / f"tv{cid:02d}.mp4"
    inputs = cut_inputs(src)
    render_context = input_context(proj, sb_path, cid, inputs, board_bytes)
    render_assets = {} if render_context is not None else None
    if render_assets is not None and any(seg["type"] == "vo" for seg in sb["segments"]):
        render_assets = observe_assets(render_assets, caption_runtime_paths(proj))
    raw_w, raw_h, src_w, src_h = probe_video_dims(src)
    src_fps = probe_video_fps(src)
    cleanup_vfs = v4_region_filters.filters_for_cleanup(proj.get("hardsub_cleanup"), (raw_w, raw_h))
    scenes = load_scenes(pdir, cid)
    exclusions = load_exclusions(proj, cid)
    if exclusions:
        for i, seg in enumerate(sb["segments"]):
            windows = [seg["src"]] if seg["type"] == "orig" else seg.get("shots", [])
            for a, b in windows:
                check_piece(float(a), float(b), exclusions, i)
    work = pdir / "v4_work" / f"ep{ep:03d}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    src_a = None
    needs_source_audio = any(
        (seg["type"] == "orig" and seg.get("snap", True))
        or (seg["type"] == "vo" and float(seg.get("ambient", 0.0)) > 0)
        for seg in sb["segments"]
    )
    if needs_source_audio:
        src_audio_dir = pdir / "_src_audio"
        src_audio_dir.mkdir(exist_ok=True)
        src_wav = src_audio_dir / f"tv{cid:02d}_48k.wav"
        if not src_wav.is_file():
            to_wav48(src, src_wav, "highpass=f=70,lowpass=f=10000")
        render_assets = observe_assets(render_assets, [src_wav])
        src_a = read_wav(src_wav)

    prefetched_wavs = prefetch_vo_tts(sb["segments"], voice, proj, force_tts, cached_tts_only=cached_tts_only)
    plan, cues, t = [], [], 0.0
    title_at = None
    for i, seg in enumerate(sb["segments"]):
        kind = seg["type"]
        if kind == "orig":
            a0, b0 = float(seg["src"][0]), float(seg["src"][1])
            a = refine_bound(src_a, a0) if seg.get("snap", True) else a0
            b = refine_bound(src_a, b0) if seg.get("snap", True) else b0
            nf = max(1, int(round((b - a) * FPS)))
            dur = nf / FPS
            b = a + dur
            pieces = [(a, nf, None)]
            for s0, s1, txt in seg.get("subs", []):
                cues.append({"kind": "orig", "start": t + max(0.0, s0 - a), "end": t + min(s1, b) - a, "text": txt})
            plan.append({"i": i, "kind": kind, "t0": t, "dur": dur, "pieces": pieces, "src": [a, b], "seg": seg})
        else:
            wav_key = voice_cache_path(pdir, seg["text"], voice)
            seg_force = False if wav_key in prefetched_wavs else force_tts
            wav0, vd = synth(seg["text"], voice, proj, seg_force, cached_tts_only=cached_tts_only)
            render_assets = observe_assets(render_assets, [wav0])
            wav = work / f"vo_{i:02d}.wav"
            to_wav48(wav0, wav, VO_FX)
            prev_orig = i > 0 and sb["segments"][i - 1]["type"] == "orig"
            lead = float(seg.get("lead", 0.3 if prev_orig else 0.14))
            tail = float(seg.get("tail", 0.25))
            total = lead + vd + tail
            nf_total = int(math.ceil(total * FPS))
            dur = nf_total / FPS
            raw = plan_vo_pieces(seg["shots"], dur, scenes)
            pieces, acc_f = [], 0
            for k, (s0, d) in enumerate(raw):
                nf = int(round(d * FPS)) if k < len(raw) - 1 else nf_total - acc_f
                nf = max(1, nf)
                acc_f += nf
                kb = seg.get("kb", ["in", "out"][k % 2]) if seg.get("kb", "auto") != "none" else None
                pieces.append((s0, nf, kb))
            chars = cached_whisper_chars(wav, proj)
            for txt, c0, c1 in clause_times(seg["text"], vd, chars):
                cues.append({"kind": "vo", "start": t + lead + c0, "end": t + lead + min(c1, vd + 0.1), "text": txt})
            if seg.get("title_card"):
                title_at = t + 0.1
            plan.append({"i": i, "kind": kind, "t0": t, "dur": dur, "pieces": pieces, "wav": str(wav), "vo_dur": vd,
                         "lead": lead, "seg": seg})
        t += plan[-1]["dur"]
    total_dur = t
    N = int(round(total_dur * SR)) + SR

    recipes, clips = [], []
    for p in plan:
        for s0, nf, kb in p["pieces"]:
            if exclusions:
                check_piece(s0, s0 + nf / FPS, exclusions, p["i"])
            clips.append(work / f"c{len(clips) + 1:03d}.mp4")
            recipes.append(piece_recipe(src, s0, nf, kb, src_w, src_h, crop_y_bias, crop_edge_pct, cleanup_vfs, src_fps))
    recipe_keys = [hashlib.sha256(json.dumps(list(map(str, recipe))).encode()).hexdigest() for recipe in recipes]
    reusable = cached_cuts(reuse_cuts_from, inputs)
    reused = 0
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = []
        for cp, recipe, key in zip(clips, recipes, recipe_keys):
            if key in reusable and copy_cached_cut(reuse_cuts_from, reusable[key], cp):
                reused += 1
            else:
                futs.append(ex.submit(run, [*recipe, cp]))
        for f in futs:
            f.result()
    inputs_still_match = inputs is not None and cut_inputs(src) == inputs
    if reused:
        if not inputs_still_match:
            raise RuntimeError("复用剪切片段期间片源或 FFmpeg 发生变化")
        print(f"[V5 REUSE] 复用 {reused}/{len(clips)} 个未改动片段", flush=True)
    (work / "list.txt").write_text("".join(f"file '{c.name}'\n" for c in clips), encoding="utf-8")

    vo_bus = np.zeros(N, np.float32)
    orig_bus = np.zeros(N, np.float32)
    amb_bus = np.zeros(N, np.float32)
    sfx_bus = np.zeros(N, np.float32)
    bgm_gain = np.full(N, float(sb.get("bgm_gap_gain", 0.26)), np.float32)
    for p in plan:
        s0 = int(round(p["t0"] * SR))
        s1 = min(N, s0 + int(round(p["dur"] * SR)))
        seg = p["seg"]
        if p["kind"] == "orig":
            a, b = p["src"]
            piece = clean_orig(src, a, b, work / f"orig_{p['i']:02d}.wav")
            g = 10 ** ((-18.5 - rms_db(piece)) / 20) if len(piece) else 1.0
            piece = fade(piece * min(g, 5.0) * float(seg.get("gain", 1.0)), 0.10, 0.15)
            n = min(len(piece), s1 - s0)
            orig_bus[s0:s0 + n] += piece[:n]
            bgm_gain[s0:s1] = float(seg.get("bgm", 0.0))
        else:
            va = read_wav(Path(p["wav"]))
            va = va * 10 ** ((-17.5 - rms_db(va)) / 20)
            o = s0 + int(p["lead"] * SR)
            n = min(len(va), N - o)
            vo_bus[o:o + n] += va[:n]
            bgm_gain[s0:s1] = float(seg.get("bgm", 0.15))
            amb = float(seg.get("ambient", 0.0))
            if amb > 0:
                cur = s0
                for st, nf, _ in p["pieces"]:
                    ln = int(round(nf / FPS * SR))
                    chunk = src_a[int(st * SR): int(st * SR) + ln]
                    chunk = fade(chunk, 0.02, 0.02) * amb
                    m = min(len(chunk), N - cur)
                    amb_bus[cur:cur + m] += chunk[:m]
                    cur += ln
        for sfx in seg.get("sfx", []):
            kind, gain = sfx[0], float(sfx[2]) if len(sfx) > 2 else 0.5
            raw_off = sfx[1] if len(sfx) > 1 else 0.0
            off = (p["dur"] + float(raw_off[3:] or 0)) if (isinstance(raw_off, str) and raw_off.startswith("end")) else float(raw_off)
            fx = synth_sfx(kind) * gain
            pos = max(0, s0 + int(off * SR) - (int(0.4 * SR) if kind == "whoosh" else 0))
            m = min(len(fx), N - pos)
            sfx_bus[pos:pos + m] += fx[:m]

    cues_bgm = sb.get("bgm", [{"slug": "drama_nostalgic_piano", "from_seg": 0}])
    bgm = np.zeros(N, np.float32)
    starts = [(plan[int(c["from_seg"])]["t0"], c["slug"], float(c.get("offset", 0.0))) for c in cues_bgm]
    for j, (st, slug, off) in enumerate(starts):
        en = starts[j + 1][0] if j + 1 < len(starts) else total_dur + 1
        s0, s1 = int(st * SR), min(N, int(en * SR) + int(1.5 * SR))
        tr = bgm_track(bgm_lib, slug, int(off * SR) + (s1 - s0))[int(off * SR):]
        render_assets = observe_assets(render_assets, [bgm_lib / "_norm48k" / f"{slug}_v4_mono48k.wav"],
                                       optional=(bgm_lib / f"{slug}.mp3",))
        tr = tr[: s1 - s0].copy()
        xf = int(1.5 * SR)
        if j > 0:
            tr[:xf] *= np.linspace(0, 1, xf, dtype=np.float32)
        if j + 1 < len(starts):
            tr[-xf:] *= np.linspace(1, 0, xf, dtype=np.float32)
        bgm[s0:s0 + len(tr)] += tr
    win = int(0.6 * SR)
    bgm_gain = smooth_bgm_gain(bgm_gain, win)
    # V5：高潮揭晓前短暂骤静（orig 段设 "reveal_pause": 0.25~0.40 时，在原声开口前干脆收静 BGM 留出反转呼吸空拍）
    for p in plan:
        if p["kind"] == "orig":
            rp = float(p["seg"].get("reveal_pause", 0.0) or 0.0)
            if rp > 0.0:
                rp = min(0.42, max(0.12, rp))
                s_orig = int(round(p["t0"] * SR))
                s_drop = max(0, s_orig - int(round(rp * SR)))
                ramp = min(int(0.04 * SR), max(1, (s_orig - s_drop) // 3))
                if s_drop + ramp < s_orig:
                    bgm_gain[s_drop: s_drop + ramp] *= np.linspace(1.0, 0.0, ramp, dtype=np.float32)
                    bgm_gain[s_drop + ramp: s_orig] = 0.0
    edge = int(0.8 * SR)
    bgm_gain[:edge] *= np.linspace(0.3, 1, edge, dtype=np.float32)
    tail_n = int(2.4 * SR)
    end_s = int(total_dur * SR)
    bgm_gain[end_s - tail_n:end_s] *= np.linspace(1, 0.0, tail_n, dtype=np.float32)
    bgm_gain[end_s:] = 0

    mix = vo_bus * 1.0 + orig_bus * 1.0 + amb_bus + sfx_bus * 0.6 + bgm * bgm_gain
    mix = np.nan_to_num(mix[:end_s], nan=0.0, posinf=0.0, neginf=0.0)
    pk = float(np.max(np.abs(mix)) + 1e-9)
    if pk > 0.95:
        mix *= 0.95 / pk
    raw_wav = work / "mix_raw.wav"
    write_wav(raw_wav, mix)
    p1 = run(["ffmpeg", "-v", "info", "-i", raw_wav, "-af", "loudnorm=I=-16:TP=-2.8:LRA=9:print_format=json", "-f", "null", "-"], check=False)
    m = re.search(r"\{[\s\S]*?\"input_i\"[\s\S]*?\}", p1.stderr)
    ln = "loudnorm=I=-16:TP=-2.8:LRA=9"
    if m:
        j = json.loads(m.group(0))
        ln += (f":measured_I={j['input_i']}:measured_TP={j['input_tp']}:measured_LRA={j['input_lra']}"
               f":measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true")
    norm_wav = work / "mix_norm.wav"
    run(["ffmpeg", "-v", "error", "-y", "-i", raw_wav, "-af", ln, "-ar", SR, "-ac", "2", "-c:a", "pcm_s16le", norm_wav])

    ass = work / "subs.ass"
    write_ass(ass, cues, album, ep, case_name, title_at, hook_banner=str(sb.get("hook_banner") or ""))
    render_assets = observe_assets(render_assets, [ass, norm_wav])
    out_root.mkdir(parents=True, exist_ok=True)
    title = v4_common.publish_title(proj, f"{album}—{case_name}—第{ep:03d}集")
    final = out_root / f"{title}.mp4"
    ass_esc = str(ass).replace("\\", "/").replace(":", "\\:")
    staged = final.with_name(f".{final.stem}.{uuid4().hex}.part")
    try:
        run(["ffmpeg", "-filter_threads", "2", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", work / "list.txt", "-i", norm_wav,
             "-vf", f"ass='{ass_esc}'", "-map", "0:v", "-map", "1:a", "-t", f"{total_dur:.3f}",
             "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", FPS,
             "-c:a", "aac", "-b:a", "192k", "-ar", SR, "-movflags", "+faststart", "-f", "mp4", staged])
    except (OSError, RuntimeError):
        try:
            staged.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    vo_t = sum(p["dur"] for p in plan if p["kind"] == "vo")
    manifest = {"file": str(final), "duration": round(total_dur, 2), "segments": len(plan),
                "shots": len(clips), "avg_shot": round(total_dur / len(clips), 2),
                "vo_share": round(vo_t / total_dur, 3), "orig_share": round(1 - vo_t / total_dur, 3),
                "voice": voice, "cues": cues,
                "plan": [{k2: v for k2, v in p.items() if k2 != "seg"} for p in plan]}
    if inputs_still_match:
        manifest["cut_cache"] = {"version": 1, "inputs": inputs, "files": {
            key: {"name": cp.name, "stat": media_identity(cp)} for key, cp in zip(recipe_keys, clips)
        }}
    if render_context is not None and input_context(proj, sb_path, cid, cut_inputs(src)) == render_context:
        add_receipt(manifest, staged, render_context, render_assets, work)
    save_manifest(work / "manifest.json", manifest)
    for delay in (0, 0.25, 0.5, 1, 2, 4, 8):
        if delay:
            time.sleep(delay)
        try:
            staged.replace(final)
            break
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (32, 33) or delay == 8:
                raise
    print(f"[V4 OK] {final.name} | {total_dur:.1f}s | {len(clips)} shots (avg {manifest['avg_shot']}s) | "
          f"VO {manifest['vo_share']*100:.0f}% / 原声 {manifest['orig_share']*100:.0f}%", flush=True)
    return manifest


if __name__ == "__main__":
    from v5_resume import project_lock

    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", required=True)
    ap.add_argument("--storyboard", required=True)
    ap.add_argument("--force-tts", action="store_true")
    a = ap.parse_args()
    proj = v4_common.load_project(a.project_dir)
    sb_p = Path(a.storyboard)
    if not sb_p.is_absolute():
        sb_p = proj["project_dir"] / sb_p
    data = json.loads(sb_p.read_text(encoding="utf-8-sig"))
    with project_lock(proj["project_dir"] / "v4_reports", f"ep{int(data['episode']):03d}"):
        build(proj, sb_p, a.force_tts)
