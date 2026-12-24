"""Multi-core C++17 solver orchestrator for 2D tile-push pair elimination puzzles."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time

from .build import build_cpp_solver
from .tile_push_verifier import verify_tile_push


def solve_tile_push(
    grid: list[list[int]],
    seconds: float = 15.0,
    *,
    workers: int | None = None,
    seed: int = 1,
    cancel_event: threading.Event | None = None,
) -> dict:
    """Race multiple C++17 Zobrist-DFS workers and independently verify the winning solution."""
    started = time.monotonic()
    binary = build_cpp_solver("tile_push_dfs")
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    if rows == 0 or cols == 0:
        raise ValueError("Empty grid")

    cpu = os.cpu_count() or 4
    n_workers = max(1, min(workers or max(1, min(4, cpu - 2 if cpu >= 4 else cpu)), cpu))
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

    visited = 0
    best_depth = 0
    statuses: list[str] = []

    try:
        for slot in range(n_workers):
            header = f"{rows} {cols} {seconds:.3f} {seed + slot * 1009}\n"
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

        deadline = started + seconds + 1.0
        active = list(jobs)
        while active and time.monotonic() < deadline:
            if cancel_event and cancel_event.is_set():
                return {"status": "cancelled", "steps": [], "elapsedSeconds": round(time.monotonic() - started, 3)}
            still: list[subprocess.Popen] = []
            for p in active:
                if p.poll() is None:
                    still.append(p)
                    continue
                stdout = p.stdout.read() if p.stdout else ""
                stderr = p.stderr.read() if p.stderr else ""
                p.wait()
                if p.returncode != 0:
                    raise RuntimeError(stderr.strip() or f"Tile-push solver failed (rc={p.returncode})")
                res = json.loads(stdout)
                visited += int(res.get("visited", 0))
                best_depth = max(best_depth, int(res.get("bestDepth", 0)))
                statuses.append(res["status"])
                if res["status"] == "solved":
                    ver = verify_tile_push(grid, res["moves"])
                    return {
                        "status": "solved",
                        "backend": "tile_push_dfs_cpp",
                        "visited": visited,
                        "bestDepth": best_depth,
                        "workers": n_workers,
                        "elapsedSeconds": round(time.monotonic() - started, 3),
                        **ver,
                    }
                if res["status"] == "unsatisfiable":
                    return {
                        "status": "unsatisfiable",
                        "backend": "tile_push_dfs_cpp",
                        "visited": visited,
                        "bestDepth": best_depth,
                        "workers": n_workers,
                        "elapsedSeconds": round(time.monotonic() - started, 3),
                    }
            active = still
            if active:
                time.sleep(0.02)
    finally:
        stop_jobs()

    status = "timeout" if "timeout" in statuses or time.monotonic() >= started + seconds else "search_exhausted"
    return {
        "status": status,
        "backend": "tile_push_dfs_cpp",
        "visited": visited,
        "bestDepth": best_depth,
        "workers": n_workers,
        "elapsedSeconds": round(time.monotonic() - started, 3),
    }
