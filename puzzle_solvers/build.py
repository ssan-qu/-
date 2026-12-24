"""On-demand C++17 native binary builder for puzzle_solvers."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile


CPP_DIR = Path(__file__).resolve().parents[1] / "cpp"


def build_cpp_solver(name: str, *, force: bool = False) -> Path:
    """Compile cpp/<name>.cpp into cpp/<name> with -O3 -std=c++17 when missing or stale."""
    source = CPP_DIR / f"{name}.cpp"
    if not source.is_file():
        raise FileNotFoundError(f"C++ solver source not found: {source}")
    binary = source.with_suffix("")
    if (
        not force
        and binary.is_file()
        and binary.stat().st_mtime >= source.stat().st_mtime
    ):
        return binary

    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if not compiler:
        raise RuntimeError("Missing C++17 compiler (clang++ or g++ required)")

    with tempfile.TemporaryDirectory(prefix="puzzle-build-", dir=CPP_DIR) as tmp:
        out = Path(tmp) / binary.name
        cmd = [compiler, "-O3", "-std=c++17", str(source), "-o", str(out)]
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
        out.replace(binary)
    return binary
