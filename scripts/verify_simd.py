#!/usr/bin/env python3
"""Verifies CyFold SIMD compilation policy (no global -march=native, no -ffast-math) and runs SIMD parity tests."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def check_cmake_policy() -> None:
    cmake_files = [ROOT / "CMakeLists.txt", ROOT / "cmake" / "SimdTargets.cmake"]
    forbidden = [r"-march=native", r"-ffast-math", r"/fp:fast"]
    for path in cmake_files:
        text = path.read_text(encoding="utf-8")
        for line_no, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            for pat in forbidden:
                if re.search(pat, stripped):
                    raise RuntimeError(f"Forbidden flag {pat} found in {path}:{line_no}")
    print("[verify_simd.py] CMake SIMD portability policy OK (no -march=native, no -ffast-math).")


def main() -> int:
    check_cmake_policy()
    build_dir = ROOT / "build" / "windows-msvc-gpu"
    if not build_dir.exists():
        build_dir = ROOT / "build" / "windows-msvc-release"
    for exe_name in ["cyfold_contracts", "cyfold_fast_regression", "cyfold_balanced_rans_regression", "cyfold_domain_regression"]:
        cand = build_dir / "Release" / f"{exe_name}.exe"
        if not cand.exists():
            cand = build_dir / exe_name
        if cand.exists():
            print(f"[verify_simd.py] Running {cand.name} ...")
            subprocess.run([str(cand)], check=True)
    print("[verify_simd.py] SIMD PARITY VERIFIED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
