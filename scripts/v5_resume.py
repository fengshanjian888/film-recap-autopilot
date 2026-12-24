"""Resume the V5 pipeline using its on-disk artifacts and existing workers."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time

import v4_common
from v5_render_receipt import media_identity


KIT = Path(__file__).resolve().parent
CUDA_DIR = v4_common.DEFAULT_SHARED_ROOT / 'example_drama_制作' / '_cuda_runtime'


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return None


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as tmp:
        try:
            json.dump(data, tmp, ensure_ascii=False, indent=2)
            tmp.write('\n')
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


@contextmanager
def project_lock(folder, name='production'):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f'.v5_{name}.lock').open('a+b') as lock:
        lock.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError('这个项目已有一个 V5 续跑命令在执行') from error
        yield


def episode_state(project, target, *, include_reason=False):
    ep, case = int(target['ep']), int(target['case_id'])
    root = project['project_dir']
    board = root / 'v4_storyboards' / f'ep{ep:03}.json'
    exclusions = root / 'source_exclusions' / f'tv{case:02}.json'
    movie = project['out_dir'] / f"{v4_common.publish_title(project, target['title'])}.mp4"
    qa_path = root / 'v4_work' / f'ep{ep:03}' / 'qa.json'
    qa = read_json(qa_path)
    report_matches = isinstance(qa, dict) and qa.get('file') == movie.name
    if report_matches and 'rendered_movie_identity' in qa:
        current_identity = media_identity(movie)
        report_matches = current_identity is not None and qa['rendered_movie_identity'] == current_identity
    movie_present = movie.is_file() and movie.stat().st_size > 0
    if movie_present and report_matches:
        movie_time = movie.stat().st_mtime_ns
        inputs_current = all(not p.is_file() or movie_time >= p.stat().st_mtime_ns for p in (board, exclusions))
        qa_current = qa_path.stat().st_mtime_ns >= movie_time
        fresh = qa_current and inputs_current
        if fresh and qa.get('pass') is True:
            return {'ep': ep, 'state': 'passed'}
    else:
        fresh = False

    draft = read_json(board)
    if not (root / '_tv_cache' / f'tv{case:02}.mp4').is_file():
        state = 'missing_source'
    elif not board.is_file():
        has_inputs = ((root / 'transcripts' / f'tv{case:02}.txt').is_file()
                      and (root / 'shots' / f'tv{case:02}_scenes.json').is_file())
        state = 'needs_draft' if has_inputs else 'needs_prepare'
    elif not isinstance(draft, dict) or not draft.get('segments'):
        state = 'invalid_draft'
    elif not (root / 'shots' / f'tv{case:02}_scenes.json').is_file():
        state = 'needs_index'
    elif fresh and qa.get('pass') is False:
        state = 'qa_failed'
    else:
        state = 'needs_render'
    row = {'ep': ep, 'state': state}
    if include_reason and state == 'needs_render':
        if not movie_present:
            reason = '成片缺失或为空'
        elif not report_matches:
            reason = '质检缺失或未匹配当前成片'
        elif not inputs_current:
            reason = '分镜或排除区间晚于成片'
        elif not qa_current:
            reason = '现存成片晚于质检报告，先抽查当前文件'
        else:
            reason = '质检结果缺少明确结论'
        row['reason'] = reason
    if state == 'qa_failed':
        row['qa'] = {k: qa.get(k) for k in ('dur', 'LUFS', 'TP', 'black', 'freezes_gt12', 'silences_gt08', 'frame_timing')}
    return row


def show_status(project, targets, report=None, *, summary=False):
    state_options = {"include_reason": True} if summary else {}
    rows = [episode_state(project, t, **state_options) for t in targets]
    print(f"[V5] {project['album']} 本轮 {len(rows)} 集")
    for state in dict.fromkeys(r['state'] for r in rows):
        matching = [r for r in rows if r['state'] == state]
        if summary or state == 'passed':
            print(f"  {state}: {len(matching)}")
            if summary and state == 'needs_render':
                for reason in dict.fromkeys(r['reason'] for r in matching):
                    eps = [r['ep'] for r in matching if r['reason'] == reason]
                    sample = ' '.join(map(str, eps[:5]))
                    remaining = f" 等 {len(eps)} 集" if len(eps) > 5 else ""
                    print(f"    {reason} | {sample}{remaining}")
        else:
            print(f"  {state}: {len(matching)} 集号 {' '.join(str(r['ep']) for r in matching)}")
    if report:
        save_json(report, {'album': project['album'], 'at': datetime.now().astimezone().isoformat(), 'episodes': rows})
    return rows


def run_worker(project, script, options, log):
    script = KIT / script if isinstance(script, str) else script
    env = os.environ.copy()
    env.update(PYTHONUTF8='1', OPENBLAS_NUM_THREADS='1')
    if CUDA_DIR.is_dir():
        env.setdefault('V4_CUDA_DIR', str(CUDA_DIR))
    cmd = [sys.executable, '-u', str(script), '--project-dir', str(project['project_dir']), *map(str, options)]
    print(f">>> {script.name} {' '.join(map(str, options))}", flush=True)
    with log.open('a', encoding='utf-8') as output:
        output.write(f'\n>>> {script.name} {options}\n')
        output.flush()
        started_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
        started = time.perf_counter()
        code = None
        try:
            code = subprocess.run(cmd, stdout=output, stderr=subprocess.STDOUT, env=env, check=False).returncode
        finally:
            metric = {
                "script": script.name,
                "started_at": started_at,
                "elapsed_s": round(time.perf_counter() - started, 3),
                "returncode": code,
            }
            output.write("\n[V5 STAGE] " + json.dumps(metric, ensure_ascii=False) + "\n")
    if code:
        print(f'[V5] {script.name} 返回 {code}，详见 {log}', flush=True)
    return code


def prepare(project, targets, log, *, shared_guide=False):
    root = project['project_dir']
    rows = [episode_state(project, t) for t in targets]
    states = {r['ep']: r['state'] for r in rows}
    drafts = {'needs_draft', 'needs_prepare'}
    draft_cases = {int(t['case_id']) for t in targets if states[t['ep']] in drafts}
    cases = draft_cases | {int(t['case_id']) for t in targets if states[t['ep']] == 'needs_index'}
    need_asr = sorted(c for c in draft_cases if not (root / 'transcripts' / f'tv{c:02}.txt').is_file())
    need_index = sorted(c for c in cases if not (root / 'shots' / f'tv{c:02}_scenes.json').is_file())
    results = []
    if need_asr:
        cuda = ['--cuda-dir', str(CUDA_DIR)] if CUDA_DIR.is_dir() else []
        results.append(run_worker(project, 'v4_transcribe.py', ['--cases', *need_asr, *cuda], log))
    if need_index:
        results.append(run_worker(project, 'v4_index_batch.py', ['--cases', *need_index], log))
    writable = [t['ep'] for t in targets if states[t['ep']] in drafts
                and (root / 'transcripts' / f"tv{int(t['case_id']):02}.txt").is_file()
                and (root / 'shots' / f"tv{int(t['case_id']):02}_scenes.json").is_file()]
    if writable:
        pack_options = ['--eps', *writable, '--skip-existing', '--no-open']
        if shared_guide:
            pack_options.append('--shared-guide')
        results.append(run_worker(project, 'v4_pack_writer_tasks.py', pack_options, log))
    return not any(results)


def alignment_inputs(project, target):
    root = project['project_dir']
    board = root / 'v4_storyboards' / f"ep{target['ep']:03}.json"
    source = root / '_tv_cache' / f"tv{int(target['case_id']):02}.mp4"
    stat = source.stat()
    return [hashlib.sha256(board.read_bytes()).hexdigest(), stat.st_size, stat.st_mtime_ns, project['source_lang']]


def peak_only_failure(qa):
    timing = qa.get('frame_timing') or {}
    return (isinstance(qa.get('TP'), (int, float)) and qa['TP'] > -1
            and isinstance(qa.get('LUFS'), (int, float)) and -17.2 <= qa['LUFS'] <= -14.8
            and qa.get('dur', 0) >= 75
            and not any(qa.get(k) for k in ('black', 'silences_gt08', 'freezes_gt12'))
            and not any(timing.get(k) for k in ('gaps', 'duplicates', 'missing_timestamps')))


def produce(project, targets, log, use_project_healer=False, prealigned=False):
    rows = [episode_state(project, t) for t in targets]
    ready = [r for r in rows if r['state'] in {'qa_failed', 'needs_render'}]
    if not ready:
        return
    eps = [r['ep'] for r in ready]
    by_ep = {t['ep']: t for t in targets}
    checkpoint = log.parent / 'v5_alignment.json'
    alignment = read_json(checkpoint) or {}
    to_align = [ep for ep in eps if not prealigned and alignment.get(str(ep)) != alignment_inputs(project, by_ep[ep])]
    reports = []
    if to_align:
        report = log.with_suffix('.alignment.json')
        run_worker(project, 'v4_validate_and_align.py', ['--eps', *to_align, '--fix', '--report', report], log)
        reports.extend(read_json(report) or [])
        for row in reports:
            if not row['errors']:
                ep = row['ep']
                alignment[str(ep)] = alignment_inputs(project, by_ep[ep])
        save_json(checkpoint, alignment)
    other = [ep for ep in eps if ep not in to_align]
    if other:
        report = log.with_suffix('.validation.json')
        run_worker(project, 'v4_validate_and_align.py', ['--eps', *other, '--no-align', '--report', report], log)
        reports.extend(read_json(report) or [])
    eps = sorted(row['ep'] for row in reports if not row['errors'])
    review = [row for row in reports if row.get('errors') or row.get('warnings')]
    save_json(log.with_suffix('.review.json'), review)
    if not eps:
        return
    if use_project_healer and any((project['project_dir'] / 'source_exclusions' / f"tv{int(by_ep[ep]['case_id']):02}.json").is_file()
                                  for ep in eps):
        print('[V5] 本轮有已确认的跳过区间，使用支持跳过区间的 V5 渲染器', flush=True)
        use_project_healer = False
    if use_project_healer:
        healer = project['project_dir'] / 'auto_heal_wave.py'
        if not healer.is_file():
            raise FileNotFoundError(healer)
        stale = []
        for ep in eps:
            target = by_ep[ep]
            qa = read_json(project['project_dir'] / 'v4_work' / f'ep{ep:03}' / 'qa.json') or {}
            if qa.get('pass') is True and episode_state(project, target)['state'] != 'passed':
                stale.append(ep)
        if stale:
            run_worker(project, project['project_dir'] / 'render_wave.py', ['--eps', *stale], log)
        run_worker(project, healer, ['--eps', *eps], log)
        return
    states = {ep: episode_state(project, by_ep[ep]) for ep in eps}
    manifests = {ep for ep in eps if (project['project_dir'] / 'v4_work' / f'ep{ep:03}' / 'manifest.json').is_file()}
    todo = [ep for ep, row in states.items() if row['state'] != 'passed'
            and not (ep in manifests and (row.get('qa', {}).get('black') or peak_only_failure(row.get('qa', {}))))]
    if todo:
        run_worker(project, 'v4_batch_render.py', ['--eps', *todo, '--resume-qa'], log)
    dark = [ep for ep in eps if episode_state(project, by_ep[ep]).get('qa', {}).get('black')]
    if dark:
        run_worker(project, 'v4_fix_black.py', ['--eps', *dark], log)
    peaks = [ep for ep in eps if peak_only_failure(episode_state(project, by_ep[ep]).get('qa', {}))]
    if peaks:
        run_worker(project, 'v4_batch_render.py', ['--eps', *peaks, '--repair-peaks'], log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['status', 'prepare', 'source-review', 'review', 'run', 'online', 'publish'])
    parser.add_argument('--project-dir', required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--eps', nargs='+', type=int)
    group.add_argument('--range', nargs=2, type=int, metavar=('START', 'END'))
    group.add_argument('--wave', type=int)
    parser.add_argument('--use-project-healer', action='store_true')
    parser.add_argument('--prealigned', action='store_true', help='Use only for existing drafts with verified word alignment')
    parser.add_argument('--summary', action='store_true', help='With status, print counts and the causes of needs_render')
    parser.add_argument('--shared-guide', action='store_true', help='With prepare, put common writing rules in one file')
    parser.add_argument('--scan', action='store_true', help='With source-review, make 15-second contact sheets and flag possible bumper cards')
    parser.add_argument('--account', help='Exact signed-in account name for online or publish')
    parser.add_argument('--subbatch', type=int, default=2)
    parser.add_argument('--set-finished', action='store_true')
    parser.add_argument('--wait-minutes', type=int, default=0, help='Wait for local QA or online review during publish')
    args = parser.parse_args()
    if args.summary and args.action != 'status':
        parser.error('--summary 仅用于 status')
    if args.shared_guide and args.action != 'prepare':
        parser.error('--shared-guide 仅用于 prepare')
    project = v4_common.load_project(args.project_dir)
    targets = sorted(v4_common.load_targets(project), key=lambda t: int(t['ep']))
    for t in targets:
        t['ep'] = int(t['ep'])
    known = {t['ep'] for t in targets}
    if len(known) != len(targets):
        parser.error('项目目标表有重复集号')
    if args.range:
        args.eps = range(args.range[0], args.range[1] + 1)
    if args.wave:
        start, end = v4_common.wave_case_range(project, args.wave)
        args.eps = [t['ep'] for t in targets if start <= int(t['case_id']) <= end]
    selected = known if args.eps is None else set(args.eps)
    if not selected or selected - known:
        parser.error(f'集号不存在或范围为空: {sorted(selected - known)}')
    chosen = [t for t in targets if t['ep'] in selected]
    folder = project['project_dir'] / 'v4_reports'
    if args.action == 'status':
        show_status(project, chosen, summary=args.summary)
        return 0
    if args.action == 'source-review':
        from v5_media_review import review_source
        review_source(project, {int(t['case_id']) for t in chosen}, args.scan)
        return 0
    if args.action == 'review':
        from v5_media_review import review_episodes
        return review_episodes(project, chosen)
    if args.action in {'online', 'publish'}:
        if not args.account or not 1 <= args.subbatch <= 8:
            parser.error('线上核对或续发需指定 --account，--subbatch 范围 1–8')
        if args.wait_minutes < 0:
            parser.error('--wait-minutes 不得为负值')
        if args.action == 'publish' and sorted(selected) != list(range(min(selected), max(selected) + 1)):
            parser.error('续发区间必须连续')
        from v5_publish import reconcile
        if args.action == 'online':
            return reconcile(project, targets, args, selected, folder)
        with project_lock(folder, 'publish'):
            return reconcile(project, targets, args, selected, folder)

    with project_lock(folder):
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        log = folder / f'v5_{args.action}_{stamp}.log'
        print(f"[V5] 详细日志 {log}", flush=True)
        prepared = prepare(project, chosen, log, shared_guide=args.shared_guide)
        if args.action == 'run':
            produce(project, chosen, log, args.use_project_healer, args.prealigned)
        rows = show_status(project, chosen, folder / 'v5_local_status.json')
        if not prepared or any(row['state'] in {'missing_source', 'needs_prepare', 'needs_index'} for row in rows):
            return 1
        if args.action == 'run' and any(row['state'] != 'passed' for row in rows):
            return 1
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f'[V5] {error}')
