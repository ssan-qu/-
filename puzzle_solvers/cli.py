"""Offline CLI for running and benchmarking all four combinatorial tile-puzzle solvers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from .match3_solver import solve_layered_match3
from .match3_verifier import Tile
from .sum10_solver import solve_sum10
from .tile_push_solver import solve_tile_push


def _cmd_demo(_args: argparse.Namespace) -> None:
    print("=== 1. Layered 3-Match (Reverse Beam + Cooldown) ===")
    tiles = [
        Tile(f"t{i}", (i % 6) + 1, x=(i % 6) * 8, y=(i // 6) * 8, layer=(i // 6) + 1)
        for i in range(18)
    ]
    r1 = solve_layered_match3(tiles, seconds=5.0, workers=2)
    print(json.dumps({k: v for k, v in r1.items() if k not in ("steps", "order")}, indent=2))

    print("\n=== 2. Tile-Push Pair Elimination (Zobrist DFS) ===")
    grid_push = [
        [0, 1, 0, 0],
        [1, 2, 0, 0],
        [0, 0, 2, 0],
    ]
    r2 = solve_tile_push(grid_push, seconds=5.0, workers=2)
    print(json.dumps({k: v for k, v in r2.items() if k != "steps"}, indent=2))

    print("\n=== 3. Rectangular Sum-to-10 (16x10 Beam + LNS, 0.85s) ===")
    rng = random.Random(42)
    grid_sum10 = [[rng.randint(1, 9) for _ in range(10)] for _ in range(16)]
    r3 = solve_sum10(grid_sum10, seconds=0.85)
    print(json.dumps({k: v for k, v in r3.items() if k != "steps"}, indent=2))


def _cmd_solve_json(args: argparse.Namespace) -> None:
    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if args.mode == "match3":
        tiles = [
            Tile(
                id=str(t.get("id", i)),
                type=int(t["type"]),
                x=int(t["x"]),
                y=int(t["y"]),
                layer=int(t["layer"]),
                meta_type=int(t.get("meta_type", 0)),
            )
            for i, t in enumerate(data["tiles"])
        ]
        res = solve_layered_match3(
            tiles,
            seconds=args.seconds,
            workers=args.workers,
            dynamic_seed=data.get("dynamic_seed"),
            normal_pool_size=data.get("normal_pool_size"),
        )
    elif args.mode == "tile-push":
        res = solve_tile_push(data["grid"], seconds=args.seconds, workers=args.workers)
    else:
        res = solve_sum10(data["grid"], seconds=args.seconds, workers=args.workers)

    summary = {k: v for k, v in res.items() if k not in ("steps", "order")}
    print(json.dumps(summary, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="puzzle-solvers", description="C++17 + Python combinatorial puzzle solvers")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run quick built-in synthetic benchmarks for all solvers")
    p_demo.set_defaults(func=_cmd_demo)

    p_solve = sub.add_parser("solve", help="Solve a puzzle board from a JSON file")
    p_solve.add_argument("mode", choices=("match3", "tile-push", "sum10"))
    p_solve.add_argument("input", help="Path to board JSON")
    p_solve.add_argument("--seconds", type=float, default=10.0)
    p_solve.add_argument("--workers", type=int, default=None)
    p_solve.add_argument("--output", help="Optional path to write full verified solution JSON")
    p_solve.set_defaults(func=_cmd_solve_json)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
