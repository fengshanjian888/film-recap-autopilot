"""V4 画面硬字幕/水印区域校验与 FFmpeg 擦除滤镜生成器。

吸收自《自动化剪辑工具》region_filters 设计，扩展支持跨分辨率按比例自适应缩放，
在 SAR 归一化与 16:9 裁切前对原片坐标精准执行 delogo 或黑条遮罩。
"""
from __future__ import annotations


def _clamp_box(box: list[int], size: tuple[int, int] | None, is_delogo: bool) -> list[int]:
    x, y, w, h = [int(round(v)) for v in box]
    if size:
        sw, sh = int(size[0]), int(size[1])
        pad = 2 if is_delogo else 0
        x = max(pad, min(x, sw - pad - 4))
        y = max(pad, min(y, sh - pad - 4))
        w = max(4, min(w, sw - pad - x))
        h = max(4, min(h, sh - pad - y))
    elif is_delogo:
        x, y = max(1, x), max(1, y)
        w, h = max(4, w), max(4, h)
    return [x, y, w, h]


def _scale_box(box: list[int], ref_size: list[int] | None, cur_size: tuple[int, int] | None) -> list[int]:
    if not ref_size or not cur_size or len(ref_size) != 2:
        return [int(round(v)) for v in box]
    rw, rh = int(ref_size[0]), int(ref_size[1])
    cw, ch = int(cur_size[0]), int(cur_size[1])
    if rw <= 0 or rh <= 0 or (rw == cw and rh == ch):
        return [int(round(v)) for v in box]
    sx, sy = cw / rw, ch / rh
    return [int(round(box[0] * sx)), int(round(box[1] * sy)), int(round(box[2] * sx)), int(round(box[3] * sy))]


def validate_region(region: dict | None, size: tuple[int, int] | None = None, allow_none: bool = True) -> dict:
    if not region:
        return {"mode": "none"}
    mode = region.get("mode", "none")
    allowed = ("none", "black_bar", "delogo") if allow_none else ("black_bar", "delogo")
    if mode not in allowed:
        raise ValueError(f"Invalid hardsub cleanup mode: {mode}")
    if mode == "none":
        return {"mode": "none"}
    box = region.get("box")
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError(f"Invalid cleanup box: {box}")
    return {"mode": mode, "box": _clamp_box(box, size, mode == "delogo")}


def filter_for_region(region: dict) -> str | None:
    mode = region.get("mode", "none")
    if mode == "none":
        return None
    x, y, w, h = region["box"]
    if mode == "delogo":
        return f"delogo=x={x}:y={y}:w={w}:h={h}"
    return f"drawbox=x={x}:y={y}:w={w}:h={h}:color=black:t=fill"


def filters_for_cleanup(cleanup_cfg: dict | None, raw_size: tuple[int, int] | None = None) -> list[str]:
    """根据 hardsub_cleanup 配置生成 FFmpeg 滤镜列表（空配置返回 []，零侵入）。"""
    if not cleanup_cfg or not cleanup_cfg.get("enabled", True):
        return []
    ref_size = cleanup_cfg.get("ref_size")
    out: list[str] = []

    bottom = cleanup_cfg.get("bottom") or cleanup_cfg.get("old_subtitles")
    if bottom and bottom.get("mode", "none") != "none":
        b_copy = dict(bottom)
        if "box" in b_copy:
            b_copy["box"] = _scale_box(b_copy["box"], ref_size, raw_size)
        vf = filter_for_region(validate_region(b_copy, raw_size, allow_none=True))
        if vf:
            out.append(vf)

    uppers = cleanup_cfg.get("upper") or cleanup_cfg.get("top_subtitles") or []
    for item in uppers[:12]:
        if not item or item.get("mode", "none") == "none":
            continue
        u_copy = dict(item)
        if "box" in u_copy:
            u_copy["box"] = _scale_box(u_copy["box"], ref_size, raw_size)
        vf = filter_for_region(validate_region(u_copy, raw_size, allow_none=False))
        if vf:
            out.append(vf)
    return out
