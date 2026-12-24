"""Local source review, confirmed excluded intervals, and frame timing checks."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess


def probe_source(path):
    result = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
         'stream=width,height,sample_aspect_ratio,avg_frame_rate:format=duration',
         '-of', 'json', str(path)],
        capture_output=True, check=True,
    )
    probe = json.loads(result.stdout)
    return {**probe['streams'][0], 'duration': float(probe['format']['duration'])}


def load_exclusions(project, case):
    root = project['project_dir']
    path = root / 'source_exclusions' / f'tv{case:02}.json'
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(data, list):
        raise ValueError(f'{path.name} 须为跳过区间数组')
    source = root / '_tv_cache' / f'tv{case:02}.mp4'
    duration = probe_source(source)['duration']
    intervals = []
    for row in data:
        start = float(row['start'])
        end = duration if row['end'] == 'EOF' else float(row['end'])
        reason = row['reason'].strip()
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration and reason):
            raise ValueError(f'{path.name} 无效区间: {row}')
        intervals.append((start, end, reason))
    return sorted(intervals)


def excluded_overlap(start, end, intervals):
    return next(((a, b, reason) for a, b, reason in intervals if start < b and end > a), None)


def check_piece(start, end, intervals, segment):
    conflict = excluded_overlap(start, end, intervals)
    if conflict:
        a, b, reason = conflict
        raise ValueError(f'seg[{segment}] {start:.2f}–{end:.2f}s 与跳过区间 {a:.2f}–{b:.2f}s 重叠（{reason}）')


def frame_timing(path, fps):
    result = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=pts_time',
         '-of', 'json', str(path)],
        capture_output=True, check=True,
    )
    packets = json.loads(result.stdout).get('packets', [])
    ts = sorted(float(p['pts_time']) for p in packets if 'pts_time' in p)
    return {
        'frames': len(ts),
        'missing_timestamps': len(packets) - len(ts),
        'gaps': [round(b, 3) for a, b in zip(ts, ts[1:]) if b - a > 1.5 / fps],
        'duplicates': [round(b, 3) for a, b in zip(ts, ts[1:]) if b - a < 0.5 / fps],
    }


def bumper_candidates(source, duration):
    import numpy as np

    width, height = 64, 36
    result = subprocess.run(
        ['ffmpeg', '-v', 'error', '-threads', '1', '-filter_threads', '1', '-i', str(source),
         '-vf', f'fps=1,scale={width}:{height}', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'],
        capture_output=True, check=True,
    )
    frames = np.frombuffer(result.stdout, dtype=np.uint8).reshape(-1, height, width, 3)
    if not len(frames):
        return []
    edge = np.concatenate((frames[:, :3].reshape(len(frames), -1, 3), frames[:, -3:].reshape(len(frames), -1, 3),
                           frames[:, :, :3].reshape(len(frames), -1, 3), frames[:, :, -3:].reshape(len(frames), -1, 3)), axis=1)
    maximum = edge.max(axis=2).astype(float)
    saturation = ((maximum - edge.min(axis=2)) / (maximum + 1)).mean(axis=1)
    selected = (saturation > 0.45) & (maximum.mean(axis=1) > 150) & (edge.std(axis=1).mean(axis=1) < 45)
    edges = np.flatnonzero(np.diff(np.r_[False, selected, False])).tolist()
    return [
        {'start': s, 'end': e, 'review_start': max(0, s - 12),
         'review_end': round(min(e + 3, duration), 3), 'reason': '疑似彩色转场卡'}
        for s, e in zip(edges[::2], edges[1::2]) if e - s >= 2
    ]


def review_source(project, cases, scan=False):
    root = project['project_dir']
    folder = root / 'v4_reports' / 'source_review'
    folder.mkdir(parents=True, exist_ok=True)
    for case in sorted(cases):
        source = root / '_tv_cache' / f'tv{case:02}.mp4'
        facts = probe_source(source)
        info = {'case_id': case, 'file': source.name, **facts}
        if scan:
            info['candidates'] = bumper_candidates(source, facts['duration'])
            for old in folder.glob(f'tv{case:02}_sheet_*.jpg'):
                old.unlink()
            font = "fontfile='C\\:/Windows/Fonts/arial.ttf':" if Path('C:/Windows/Fonts/arial.ttf').is_file() else ''
            vf = (f"fps=1/15,scale=320:-2,setsar=1,drawtext={font}text='%{{pts\\:hms}}':x=6:y=6:"
                  "fontsize=19:fontcolor=white:box=1:boxcolor=black@0.7,tile=5x4:padding=3")
            subprocess.run(
                ['ffmpeg', '-v', 'error', '-y', '-threads', '1', '-filter_threads', '1', '-i', str(source),
                 '-vf', vf, '-fps_mode', 'vfr', str(folder / f'tv{case:02}_sheet_%02d.jpg')],
                check=True,
            )
        path = folder / f'tv{case:02}.json'
        path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f"[SOURCE] {source.name} {facts['width']}x{facts['height']} {facts['duration']:.2f}s | {path}", flush=True)


def review_episodes(project, targets):
    from v5_resume import read_json, save_json

    root = project['project_dir']
    missing = 0
    for t in targets:
        ep, case = t['ep'], int(t['case_id'])
        source = root / '_tv_cache' / f'tv{case:02}.mp4'
        work = root / 'v4_work' / f'ep{ep:03}'
        board = read_json(root / 'v4_storyboards' / f'ep{ep:03}.json')
        if not board or not source.is_file():
            print(f'[REVIEW] 第 {ep} 集缺分镜或片源')
            missing += 1
            continue
        folder = root / 'v4_reports' / 'review' / f'ep{ep:03}'
        folder.mkdir(parents=True, exist_ok=True)
        manifest = read_json(work / 'manifest.json') or {}
        rendered = {p['i']: p['src'] for p in manifest.get('plan', []) if p['kind'] == 'orig'}
        clips = []
        for i, seg in enumerate(board['segments']):
            if seg['type'] != 'orig':
                continue
            a, b = rendered.get(i, seg['src'])
            ts = [round(a + (b - a) * fraction, 3) for fraction in (0.1, 0.5, 0.9)]
            image = folder / f'orig_{i:02}.jpg'
            inputs = []
            for t0 in ts:
                inputs += ['-ss', str(t0), '-threads', '1', '-i', str(source)]
            vf = (';'.join(f'[{j}:v]scale=320:-2,setsar=1[v{j}]' for j in range(3))
                  + ';[v0][v1][v2]hstack=inputs=3')
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-filter_complex_threads', '1',
                            *inputs, '-filter_complex', vf, '-frames:v', '1', str(image)], check=True)
            clips.append({'segment': i, 'start': a, 'end': b, 'sample_times': ts,
                          'image': image.name, 'dialogue': seg.get('subs', [])})
        previews = [str(work / name) for name in ('hook_strip.jpg', 'qa_sheet.jpg') if (work / name).is_file()]
        report = folder / 'review.json'
        save_json(report, {'episode': ep, 'title': t['title'], 'source': source.name,
                           'previews': previews, 'original_clips': clips})
        print(f'[REVIEW] 第 {ep} 集 {len(clips)} 段原声 | {report}', flush=True)
    return int(missing != 0)
