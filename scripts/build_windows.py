from __future__ import annotations
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from puzzle_solvers.build import build_cpp_solver

names = ("layered_match3_beam", "dynamic_match3_hybrid", "tile_push_dfs", "sum10_beam_lns")
for name in names:
    print(f"Compiling {name}...")
    build_cpp_solver(name, force=True)

args = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile",
        "--windowed", "--name", "羊了个羊助手"]
for name in names:
    args += ["--add-binary", f"cpp/{name}.exe;cpp"]
args += ["app.py"]
subprocess.run(args, cwd=ROOT, check=True)
print("Build complete: dist/羊了个羊助手.exe")
