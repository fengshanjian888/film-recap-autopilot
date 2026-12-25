"""V4 成片硬指标质检：时长、响度、真峰值、黑场、长静音、帧率分辨率，并抽 4x4 联系表。"""
import json, re, subprocess, sys
from pathlib import Path

p = Path(sys.argv[1])
sheet_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else p.parent

def run(c, timeout: float = 300.0):
    return subprocess.run(c, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)

pr = json.loads(run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate", "-of", "json", str(p)]).stdout)
dur = float(pr["format"]["duration"])
ln = run(["ffmpeg", "-hide_banner", "-i", str(p), "-af", "ebur128=peak=true", "-f", "null", "-"]).stderr
I = re.findall(r"I:\s*(-?[\d.]+) LUFS", ln)[-1]
TP = re.findall(r"Peak:\s*(-?[\d.]+) dBFS", ln)[-1]
LRA = re.findall(r"LRA:\s*([\d.]+) LU", ln)[-1]
bl = run(["ffmpeg", "-hide_banner", "-i", str(p), "-vf", "blackdetect=d=0.3:pix_th=0.10,freezedetect=n=-60dB:d=1.2", "-an", "-f", "null", "-"]).stderr
blacks = re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", bl)
freezes = re.findall(r"freeze_start: ([\d.]+)", bl)
si = run(["ffmpeg", "-hide_banner", "-i", str(p), "-af", "silencedetect=n=-45dB:d=0.8", "-vn", "-f", "null", "-"]).stderr
sil = re.findall(r"silence_start: ([\d.]+)", si)
sheet = sheet_dir / (p.stem + "_sheet.jpg")
run(["ffmpeg", "-y", "-v", "error", "-i", str(p), "-vf", f"fps=16/{dur:.2f},scale=480:-2,tile=4x4", "-frames:v", "1", str(sheet)])
hook_strip = sheet_dir / (p.stem + "_hook10s.jpg")
run(["ffmpeg", "-y", "-v", "error", "-i", str(p), "-t", "10", "-vf", "fps=6/9.6,scale=320:-2,tile=6x1", "-frames:v", "1", str(hook_strip)])
res = {
    "file": p.name, "dur": round(dur, 2), "streams": pr["streams"],
    "LUFS": float(I), "TP": float(TP), "LRA": float(LRA),
    "black": blacks, "freezes_gt12": freezes, "silences>0.8s": sil,
    "sheet": str(sheet), "hook_strip": str(hook_strip),
}
res["pass"] = (-17.2 <= res["LUFS"] <= -14.8) and res["TP"] <= -1.0 and not blacks and not sil and not freezes
print(json.dumps(res, ensure_ascii=False, indent=1))
