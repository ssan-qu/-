"""Multi-core C++17 orchestrator for layered 3-match slot puzzles (static + dynamic)."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time

from .build import build_cpp_solver
from .match3_cooldown import optimize_cooldown_order
from .match3_verifier import (
    COOLDOWN_TILE_TYPE,
    COOLDOWN_TRIGGER_THRESHOLD,
    Tile,
    verify_match3,
)


def solve_layered_match3(
    tiles: list[Tile],
    seconds: float = 30.0,
    *,
    workers: int | None = None,
    seed: int = 0,
    dynamic_seed: list[int] | None = None,
    normal_pool_size: int | None = None,
    cooldown_type: int = COOLDOWN_TILE_TYPE,
    max_hot_pickups: int = COOLDOWN_TRIGGER_THRESHOLD - 1,
    cancel_event: threading.Event | None = None,
) -> dict:
    """Solve static/cooldown or dynamic XorShift128Plus layered 3-match puzzles in parallel."""
    has_dynamic = any(t.meta_type == 2 for t in tiles)
    if has_dynamic:
        if not dynamic_seed or len(dynamic_seed) != 4 or not any(dynamic_seed):
            raise ValueError("Dynamic meta_type==2 boards require a 4-word uint32 dynamic_seed")
        pool_n = (
            int(normal_pool_size)
            if normal_pool_size is not None
            else sum(1 for t in tiles if t.meta_type == 0)
        )
        return _solve_dynamic_cpp(
            tiles,
            seconds=seconds,
            dynamic_seed=dynamic_seed,
            normal_pool_size=pool_n,
            workers=workers,
            seed=seed,
            cancel_event=cancel_event,
        )
    return _solve_static_reverse_beam_cpp(
        tiles,
        seconds=seconds,
        workers=workers,
        seed=seed,
        cooldown_type=cooldown_type,
        max_hot_pickups=max_hot_pickups,
        cancel_event=cancel_event,
    )


def _stop_procs(procs: list[subprocess.Popen]) -> None:
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        for stream in (p.stdin, p.stdout, p.stderr):
            if stream is not None and not stream.closed:
                stream.close()


def _solve_static_reverse_beam_cpp(
    tiles: list[Tile],
    *,
    seconds: float,
    workers: int | None,
    seed: int,
    cooldown_type: int,
    max_hot_pickups: int,
    cancel_event: threading.Event | None,
) -> dict:
    started = time.monotonic()
    binary = build_cpp_solver("layered_match3_beam")
    deadline = started + seconds
    cpu = os.cpu_count() or 4
    n_workers = max(1, min(workers or max(2, min(8, cpu - 2 if cpu >= 6 else cpu)), cpu))

    unique_types = sorted({t.type for t in tiles})
    type_map = {kind: idx for idx, kind in enumerate(unique_types)}
    cd_idx = type_map.get(cooldown_type, -1)
    rows = "\n".join(f"{type_map[t.type]} {t.x} {t.y} {t.layer}" for t in tiles)

    width_schedule = (3000, 6000, 10000, 18000, 28000, 45000, 8000, 20000)
    attempts_by_slot = [0] * n_workers
    jobs: dict[int, subprocess.Popen] = {}
    visited = 0
    best_depth = 0
    completed = 0
    statuses: list[str] = []

    def launch(slot: int) -> bool:
        rem = deadline - time.monotonic()
        if rem <= 0.1 or (cancel_event and cancel_event.is_set()):
            return False
        att = attempts_by_slot[slot]
        width = min(90000, width_schedule[(slot + att * 3) % len(width_schedule)] + att * 8000)
        wseed = seed + slot + att * n_workers
        header = f"{len(tiles)} {width} {rem:.3f} {wseed} {cd_idx} {max_hot_pickups}\n"
        proc = subprocess.Popen(
            [str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdin is not None
        proc.stdin.write(header + rows + "\n")
        proc.stdin.close()
        jobs[slot] = proc
        attempts_by_slot[slot] += 1
        return True

    try:
        for slot in range(n_workers):
            if not launch(slot):
                break
        while jobs and time.monotonic() < deadline:
            if cancel_event and cancel_event.is_set():
                return {"status": "cancelled", "order": [], "elapsedSeconds": round(time.monotonic() - started, 3)}
            finished: list[int] = []
            for slot, p in list(jobs.items()):
                if p.poll() is None:
                    continue
                stdout = p.stdout.read() if p.stdout else ""
                stderr = p.stderr.read() if p.stderr else ""
                p.wait()
                for st in (p.stdout, p.stderr):
                    if st and not st.closed:
                        st.close()
                if p.returncode != 0:
                    raise RuntimeError(stderr.strip() or f"Native solver failed (rc={p.returncode})")
                res = json.loads(stdout)
                completed += 1
                visited += int(res.get("visited", 0))
                best_depth = max(best_depth, int(res.get("bestDepth", 0)))
                statuses.append(res["status"])

                if res["status"] == "solved":
                    order, opt = optimize_cooldown_order(tiles, res["order"], cooldown_type=cooldown_type)
                    ver = verify_match3(tiles, order, cooldown_type=cooldown_type)
                    jobs.pop(slot, None)
                    return {
                        "status": "solved",
                        "order": order,
                        "backend": "layered_match3_beam_cpp",
                        "visited": visited,
                        "bestDepth": len(tiles),
                        "attempts": completed,
                        "workers": n_workers,
                        "cooldownOptimization": opt,
                        "elapsedSeconds": round(time.monotonic() - started, 3),
                        **ver,
                    }
                if res["status"] == "unsatisfiable":
                    jobs.pop(slot, None)
                    return {
                        "status": "unsatisfiable",
                        "order": [],
                        "backend": "layered_match3_beam_cpp",
                        "visited": visited,
                        "bestDepth": best_depth,
                        "attempts": completed,
                        "workers": n_workers,
                        "elapsedSeconds": round(time.monotonic() - started, 3),
                    }
                finished.append(slot)
            for slot in finished:
                jobs.pop(slot, None)
                if time.monotonic() < deadline:
                    launch(slot)
            if not finished:
                time.sleep(0.03)
    finally:
        _stop_procs(list(jobs.values()))
        jobs.clear()

    status = "timeout" if time.monotonic() >= deadline or "timeout" in statuses else "search_exhausted"
    return {
        "status": status,
        "order": [],
        "backend": "layered_match3_beam_cpp",
        "visited": visited,
        "bestDepth": best_depth,
        "attempts": completed,
        "workers": n_workers,
        "elapsedSeconds": round(time.monotonic() - started, 3),
    }


def _solve_dynamic_cpp(
    tiles: list[Tile],
    *,
    seconds: float,
    dynamic_seed: list[int],
    normal_pool_size: int,
    workers: int | None,
    seed: int,
    cancel_event: threading.Event | None,
) -> dict:
    started = time.monotonic()
    binary = build_cpp_solver("dynamic_match3_hybrid")
    deadline = started + seconds
    cpu = os.cpu_count() or 4
    n_workers = max(1, min(workers or max(2, min(8, cpu - 2 if cpu >= 6 else cpu)), cpu))

    unique_types = sorted({t.type for t in tiles})
    type_map = {kind: idx for idx, kind in enumerate(unique_types)}
    rows = "\n".join(f"{type_map[t.type]} {t.x} {t.y} {t.layer} {t.meta_type}" for t in tiles)
    s0u, s0l, s1u, s1l = dynamic_seed

    width_schedule = (3000, 6000, 12000, 24000, 5000, 10000, 18000, 32000)
    attempts_by_slot = [0] * n_workers
    jobs: dict[int, subprocess.Popen] = {}
    visited = 0
    best_depth = 0
    completed = 0
    statuses: list[str] = []

    def launch(slot: int) -> bool:
        rem = deadline - time.monotonic()
        if rem <= 0.1 or (cancel_event and cancel_event.is_set()):
            return False
        att = attempts_by_slot[slot]
        width = width_schedule[(slot + att * 3) % len(width_schedule)]
        wseed = seed + slot + att * n_workers
        engine_mode = 1 if (n_workers > 1 and slot % 2 == 0) else 0
        variant = (slot // 2 + att) % (3 if engine_mode == 1 else 6)
        header = (
            f"{len(tiles)} {width} {rem:.3f} {wseed} {variant} {engine_mode} "
            f"{normal_pool_size} {s0u} {s0l} {s1u} {s1l}\n"
        )
        proc = subprocess.Popen(
            [str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdin is not None
        proc.stdin.write(header + rows + "\n")
        proc.stdin.close()
        jobs[slot] = proc
        attempts_by_slot[slot] += 1
        return True

    try:
        for slot in range(n_workers):
            if not launch(slot):
                break
        while jobs and time.monotonic() < deadline:
            if cancel_event and cancel_event.is_set():
                return {"status": "cancelled", "order": [], "elapsedSeconds": round(time.monotonic() - started, 3)}
            finished: list[int] = []
            for slot, p in list(jobs.items()):
                if p.poll() is None:
                    continue
                stdout = p.stdout.read() if p.stdout else ""
                stderr = p.stderr.read() if p.stderr else ""
                p.wait()
                for st in (p.stdout, p.stderr):
                    if st and not st.closed:
                        st.close()
                if p.returncode != 0:
                    raise RuntimeError(stderr.strip() or f"Dynamic solver failed (rc={p.returncode})")
                res = json.loads(stdout)
                completed += 1
                visited += int(res.get("visited", 0))
                best_depth = max(best_depth, int(res.get("bestDepth", 0)))
                statuses.append(res["status"])

                if res["status"] == "solved":
                    ver = verify_match3(
                        tiles,
                        res["order"],
                        seed=dynamic_seed,
                        normal_pool_size=normal_pool_size,
                    )
                    jobs.pop(slot, None)
                    return {
                        "status": "solved",
                        "order": res["order"],
                        "backend": "dynamic_match3_hybrid_cpp",
                        "visited": visited,
                        "bestDepth": len(tiles),
                        "attempts": completed,
                        "workers": n_workers,
                        "elapsedSeconds": round(time.monotonic() - started, 3),
                        **ver,
                    }
                if res["status"] == "unsatisfiable":
                    jobs.pop(slot, None)
                    return {
                        "status": "unsatisfiable",
                        "order": [],
                        "backend": "dynamic_match3_hybrid_cpp",
                        "visited": visited,
                        "bestDepth": best_depth,
                        "attempts": completed,
                        "workers": n_workers,
                        "elapsedSeconds": round(time.monotonic() - started, 3),
                    }
                finished.append(slot)
            for slot in finished:
                jobs.pop(slot, None)
                if time.monotonic() < deadline:
                    launch(slot)
            if not finished:
                time.sleep(0.03)
    finally:
        _stop_procs(list(jobs.values()))
        jobs.clear()

    status = "timeout" if time.monotonic() >= deadline or "timeout" in statuses else "search_exhausted"
    return {
        "status": status,
        "order": [],
        "backend": "dynamic_match3_hybrid_cpp",
        "visited": visited,
        "bestDepth": best_depth,
        "attempts": completed,
        "workers": n_workers,
        "elapsedSeconds": round(time.monotonic() - started, 3),
    }
