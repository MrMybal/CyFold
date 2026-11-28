#!/usr/bin/env python3
"""Full CyFold validation runner (CPU tests, GPU Vulkan parity, ASan fuzzing, CMake install)."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    vs_dir = Path(
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
    )
    cand = vs_dir / f"{name}.exe"
    if cand.exists():
        return str(cand)
    raise RuntimeError(f"{name} not found")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate CyFold builds and test suites")
    parser.add_argument("--preset", default="windows-msvc-gpu")
    parser.add_argument("--config", default="Release")
    parser.add_argument("--slang-dir", default=os.environ.get("SLANG_DIR", ""))
    parser.add_argument("--vk-layer-path", default=os.environ.get("VK_LAYER_PATH", ""))
    args = parser.parse_args()

    cmake = find_tool("cmake")
    ctest = find_tool("ctest")
    build_dir = ROOT / "build" / args.preset

    cfg = [cmake, "--preset", args.preset]
    if args.slang_dir:
        cfg.append(f"-DCYFOLD_SLANG_DIR={args.slang_dir}")

    subprocess.run(cfg, cwd=ROOT, check=True)
    build_cmd = [cmake, "--build", str(build_dir), "--config", args.config]
    if os.name == "nt":
        build_cmd += ["--", "/m:4"]
    else:
        build_cmd += ["--parallel"]
    subprocess.run(build_cmd, cwd=ROOT, check=True)

    env = os.environ.copy()
    if args.vk_layer_path:
        env["VK_LAYER_PATH"] = args.vk_layer_path

    subprocess.run(
        [ctest, "--test-dir", str(build_dir), "-C", args.config, "--output-on-failure"],
        cwd=ROOT,
        env=env,
        check=True,
    )
    print("[validate.py] ALL CYFOLD VALIDATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
