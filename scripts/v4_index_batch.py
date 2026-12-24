"""通用 V4 批量镜头切点索引调度器（2 workers，低内存占用）。

用法：python v4_index_batch.py --project-dir <PROJ> [--cases 1 2 3] [--force]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_common  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", required=True)
    ap.add_argument("--cases", type=int, nargs="*", default=[])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--cuda-scan", action="store_true", help="优先用 NVIDIA 解码和缩放")
    args = ap.parse_args()

    proj = v4_common.load_project(args.project_dir)
    pdir = proj["project_dir"]
    if args.cases:
        cids = sorted(args.cases)
    elif args.start > 0 and args.end >= args.start:
        cids = list(range(args.start, args.end + 1))
    else:
        targets = v4_common.load_targets(proj)
        cids = sorted({int(x["case_id"]) for x in targets})

    todo = [c for c in cids if args.force or not (pdir / "shots" / f"tv{c:02d}_scenes.json").is_file()]
    print(f"Total cases={len(cids)}, already indexed={len(cids)-len(todo)}, todo={len(todo)}", flush=True)
    if not todo:
        return

    idx_script = Path(__file__).resolve().parent / "v4_index.py"

    def run_one(cid: int) -> tuple[int, bool, str]:
        t0 = time.time()
        options = ["--cuda-scan"] if args.cuda_scan else []
        r = subprocess.run(
            [sys.executable, str(idx_script), "--project-dir", str(pdir), "--case", str(cid), *options],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        dt = time.time() - t0
        if r.returncode == 0:
            return cid, True, f"{r.stdout.strip()} ({dt:.1f}s)"
        return cid, False, f"RC={r.returncode} {r.stderr[-300:]}"

    t_all = time.time()
    ok_cnt, fail = 0, []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for cid, ok, msg in ex.map(run_one, todo):
            if ok:
                ok_cnt += 1
                print(f"  [OK {ok_cnt}/{len(todo)}] tv{cid:02d}: {msg}", flush=True)
            else:
                fail.append(cid)
                print(f"  [FAIL] tv{cid:02d}: {msg}", flush=True)

    print(f"=== INDEX BATCH DONE in {time.time()-t_all:.1f}s | ok={ok_cnt}/{len(todo)} fail={fail} ===", flush=True)
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
