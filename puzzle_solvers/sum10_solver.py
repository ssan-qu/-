"""Multi-core C++17 Beam + LNS optimizer for rectangular Sum-to-10 board puzzles."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time

from .build import build_cpp_solver
from .sum10_verifier import verify_sum10


def solve_sum10(
    grid: list[list[int]],
    seconds: float = 0.85,
    *,
    workers: int | None = None,
    seed: int = 1,
    cancel_event: threading.Event | None = None,
) -> dict:
    """Run multi-core C++17 Beam + Prefix-Rewind LNS portfolio and return the best verified score."""
    started = time.monotonic()
    binary = build_cpp_solver("sum10_beam_lns")
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    if rows == 0 or cols == 0:
        raise ValueError("Empty grid")

    cpu = os.cpu_count() or 4
    n_workers = max(1, min(workers or max(2, min(8, cpu - 2 if cpu >= 6 else cpu)), cpu))
    budget = max(0.2, min(15.0, float(seconds)))
    body = "\n".join(" ".join(str(int(v)) for v in row) for row in grid) + "\n"
    jobs: list[subprocess.Popen] = []

    def stop_jobs() -> None:
        for p in jobs:
            if p.poll() is None:
                p.terminate()
        for p in jobs:
            try:
                p.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            for stream in (p.stdin, p.stdout, p.stderr):
                if stream is not None and not stream.closed:
                    stream.close()
        jobs.clear()

    best_ver: dict | None = None
    total_lns = 0

    try:
        for slot in range(n_workers):
            header = f"{rows} {cols} {budget:.3f} {seed + slot * 7919} {slot}\n"
            proc = subprocess.Popen(
                [str(binary)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            assert proc.stdin is not None
            proc.stdin.write(header + body)
            proc.stdin.close()
            jobs.append(proc)

        deadline = started + budget + 2.0
        active = list(jobs)
        while active and time.monotonic() < deadline:
            if cancel_event and cancel_event.is_set():
                return {"status": "cancelled", "elapsedSeconds": round(time.monotonic() - started, 3)}
            still: list[subprocess.Popen] = []
            for p in active:
                if p.poll() is None:
                    still.append(p)
                    continue
                stdout = p.stdout.read() if p.stdout else ""
                stderr = p.stderr.read() if p.stderr else ""
                p.wait()
                if p.returncode != 0:
                    raise RuntimeError(stderr.strip() or f"Sum10 solver failed (rc={p.returncode})")
                res = json.loads(stdout)
                total_lns += int(res.get("lnsIters", 0))
                ver = verify_sum10(grid, res.get("moves") or [])
                if best_ver is None or (
                    (ver["clearedTiles"], -ver["totalSteps"])
                    > (best_ver["clearedTiles"], -best_ver["totalSteps"])
                ):
                    best_ver = ver
                    if ver["remainingTiles"] == 0:
                        return {
                            "status": "solved",
                            "backend": "sum10_beam_lns_cpp",
                            "workers": n_workers,
                            "lnsIters": total_lns,
                            "elapsedSeconds": round(time.monotonic() - started, 3),
                            **best_ver,
                        }
            active = still
            if active:
                time.sleep(0.015)
    finally:
        stop_jobs()

    if best_ver is None:
        return {
            "status": "timeout",
            "backend": "sum10_beam_lns_cpp",
            "workers": n_workers,
            "elapsedSeconds": round(time.monotonic() - started, 3),
        }

    return {
        "status": "solved",
        "backend": "sum10_beam_lns_cpp",
        "workers": n_workers,
        "lnsIters": total_lns,
        "elapsedSeconds": round(time.monotonic() - started, 3),
        **best_ver,
    }
