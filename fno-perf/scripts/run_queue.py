"""Run a queue of jobs sequentially (one GPU job at a time), resumably.

  python scripts/run_queue.py queues/rtx3090_phase6.txt

Queue file: one job per line = arguments to the env's Python (e.g.
`scripts/run_profile.py --config configs/e2.yaml --pass inference --precision fp32`).
Lines starting with # are ignored. The file is re-read before each job, so
jobs can be appended while the queue runs. Finished jobs are recorded in
<queue>.done (one line each, with exit code and duration). A failed job is
marked SKIP and the queue moves on; delete its SKIP line to retry it.
"""
import datetime as dt
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    qf = Path(sys.argv[1])
    done_f = qf.with_suffix(qf.suffix + ".done")
    while True:
        done = set()
        if done_f.exists():
            for ln in done_f.read_text(encoding="utf-8").splitlines():
                parts = ln.split("\t")
                if len(parts) >= 3 and parts[1] in ("0", "SKIP"):
                    done.add(parts[2])
        jobs = [ln.strip() for ln in qf.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.strip().startswith("#")]
        todo = [j for j in jobs if j not in done]
        if not todo:
            print(f"[queue] all {len(jobs)} jobs done", flush=True)
            return
        job = todo[0]
        print(f"\n[queue] {dt.datetime.now():%Y-%m-%d %H:%M:%S}  job {len(jobs)-len(todo)+1}/{len(jobs)}: {job}", flush=True)
        t0 = time.time()
        p = subprocess.run([sys.executable, *shlex.split(job, posix=True)], cwd=ROOT)
        dur = time.time() - t0
        with open(done_f, "a", encoding="utf-8") as f:
            f.write(f"{dt.datetime.now():%Y-%m-%dT%H:%M:%S}\t{p.returncode}\t{job}\t{dur:.0f}s\n")
        print(f"[queue] exit {p.returncode} after {dur/60:.1f} min", flush=True)
        if p.returncode != 0:
            # record failure and move on; a failed job is retried only if the queue is restarted
            with open(done_f, "a", encoding="utf-8") as f:
                f.write(f"{dt.datetime.now():%Y-%m-%dT%H:%M:%S}\tSKIP\t{job}\tfailed\n")
            done.add(job)
            # mark as skipped for this session
            jobs_skip = qf.with_suffix(qf.suffix + ".skip")
            with open(jobs_skip, "a", encoding="utf-8") as f:
                f.write(job + "\n")


if __name__ == "__main__":
    main()
