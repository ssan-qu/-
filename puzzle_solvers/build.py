"""Build and locate native C++17 solvers, including PyInstaller bundles."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if getattr(sys, "frozen", False):
    CPP_DIR = Path(sys._MEIPASS) / "cpp"
else:
    CPP_DIR = Path(__file__).resolve().parents[1] / "cpp"


def build_cpp_solver(name: str, *, force: bool = False) -> Path:
    source = CPP_DIR / f"{name}.cpp"
    suffix = ".exe" if os.name == "nt" else ""
    binary = CPP_DIR / f"{name}{suffix}"
    if not source.is_file():
        # Frozen builds contain the precompiled executable but not C++ sources.
        if binary.is_file():
            return binary
        raise FileNotFoundError(f"C++ solver source/binary not found: {source}")
    if not force and binary.is_file() and binary.stat().st_mtime >= source.stat().st_mtime:
        return binary

    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if not compiler:
        if binary.is_file():
            return binary
        raise RuntimeError("Missing C++17 compiler (clang++ or g++ required)")
    with tempfile.TemporaryDirectory(prefix="puzzle-build-", dir=CPP_DIR) as tmp:
        out = Path(tmp) / binary.name
        cmd = [compiler, "-O3", "-std=c++17", str(source), "-o", str(out)]
        if os.name == "nt":
            cmd[1:1] = ["-static", "-static-libgcc", "-static-libstdc++"]
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=120)
        out.replace(binary)
    return binary
