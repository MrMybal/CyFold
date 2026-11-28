#!/usr/bin/env python3
"""Offline cross-platform build helper for CyFold (zero network fetches)."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_cmake() -> str:
    found = shutil.which("cmake")
    if found:
        return found
    vs_cmake = Path(
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
    )
    if vs_cmake.exists():
        return str(vs_cmake)
    raise RuntimeError("cmake executable not found in PATH or standard VS 2022 location")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build CyFold offline via CMake")
    parser.add_argument("--preset", default="windows-msvc-release", help="CMake configure preset")
    parser.add_argument("--config", default="Release", choices=["Release", "Debug"])
    parser.add_argument("--gpu-tests", action="store_true", help="Enable CYFOLD_BUILD_GPU_TESTS")
    parser.add_argument("--measurements", action="store_true", help="Enable CYFOLD_BUILD_MEASUREMENTS")
    parser.add_argument("--slang-dir", default=os.environ.get("SLANG_DIR", ""), help="Optional Slang SDK directory")
    parser.add_argument("--cykive-prefix", default="", help="Optional CyKive CMake install prefix")
    parser.add_argument("--install-prefix", default="", help="Optional cmake --install prefix")
    args = parser.parse_args()

    cmake = find_cmake()
    build_dir = ROOT / "build" / args.preset

    cfg_cmd = [cmake, "--preset", args.preset]
    if args.gpu_tests:
        cfg_cmd.append("-DCYFOLD_BUILD_GPU_TESTS=ON")
    if args.measurements:
        cfg_cmd.append("-DCYFOLD_BUILD_MEASUREMENTS=ON")
    if args.slang_dir:
        cfg_cmd.append(f"-DCYFOLD_SLANG_DIR={args.slang_dir}")
    if args.cykive_prefix:
        cfg_cmd.append(f"-DCMAKE_PREFIX_PATH={args.cykive_prefix}")

    subprocess.run(cfg_cmd, cwd=ROOT, check=True)
    build_cmd = [cmake, "--build", str(build_dir), "--config", args.config]
    if os.name == "nt":
        build_cmd += ["--", "/m:4"]
    else:
        build_cmd += ["--parallel"]
    subprocess.run(build_cmd, cwd=ROOT, check=True)

    if args.install_prefix:
        subprocess.run(
            [cmake, "--install", str(build_dir), "--config", args.config, "--prefix", args.install_prefix],
            cwd=ROOT,
            check=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
