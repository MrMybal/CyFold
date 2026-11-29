#!/usr/bin/env python3
"""Cross-compile CyFold::Core for Android ARM64 (NEON) using Android NDK (offline)."""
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
    raise RuntimeError("cmake not found")


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-compile CyFold for Android ARM64")
    parser.add_argument("--ndk", default=os.environ.get("ANDROID_NDK_HOME", os.environ.get("NDK_ROOT", "")))
    parser.add_argument("--abi", default="arm64-v8a")
    parser.add_argument("--platform", default="android-26")
    parser.add_argument("--tests", action="store_true", help="Also build the CPU regression tests")
    parser.add_argument("--run-on-device", action="store_true",
                        help="Push the tests to the connected adb device (/data/local/tmp) and run them (implies --tests)")
    parser.add_argument("--adb", default=shutil.which("adb") or "adb", help="adb executable")
    parser.add_argument("--gpu-shaders", default="",
                        help="Directory with prebuilt Decode*.cs.spv (e.g. from a Windows build with slangc): "
                             "also builds the Vulkan GPU tests, pushes the shaders and runs them on the device GPU")
    args = parser.parse_args()

    if not args.ndk:
        print("Error: set --ndk or NDK_ROOT / ANDROID_NDK_HOME", file=sys.stderr)
        return 1

    toolchain = Path(args.ndk) / "build" / "cmake" / "android.toolchain.cmake"
    if not toolchain.exists():
        print(f"Error: Android toolchain not found at {toolchain}", file=sys.stderr)
        return 1

    remote_dir = "/data/local/tmp/cyfold_tests"
    remote_spv = f"{remote_dir}/spv"
    if args.gpu_shaders:
        args.run_on_device = True
    if args.run_on_device:
        args.tests = True

    cmake = find_cmake()
    ninja = shutil.which("ninja") or r"C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
    build_dir = ROOT / "build" / f"android-{args.abi}"

    cmd = [
        cmake,
        "-S", str(ROOT),
        "-B", str(build_dir),
        "-G", "Ninja",
        f"-DCMAKE_MAKE_PROGRAM={ninja}",
        f"-DCMAKE_TOOLCHAIN_FILE={toolchain}",
        f"-DANDROID_ABI={args.abi}",
        f"-DANDROID_PLATFORM={args.platform}",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCYFOLD_BUILD_TESTS={'ON' if args.tests else 'OFF'}",
        # GPU tests load SPIR-V from a path baked in at build time: point it at the device copy.
        f"-DCYFOLD_BUILD_GPU_TESTS={'ON' if args.gpu_shaders else 'OFF'}",
        f"-DCYFOLD_PREBUILT_SHADER_DIR={remote_spv if args.gpu_shaders else ''}",
        "-DCYFOLD_BUILD_CYKIVE_BRIDGE=OFF",
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    subprocess.run([cmake, "--build", str(build_dir), "--parallel"], cwd=ROOT, check=True)
    print(f"[build_android.py] Built CyFold::Core for Android {args.abi} at {build_dir}")

    if args.run_on_device:
        tests = sorted(p for p in build_dir.glob("cyfold_*_regression") if p.is_file())
        tests += [p for p in [build_dir / "cyfold_contracts"] if p.is_file()]
        if not tests:
            print("Error: no test executables found", file=sys.stderr)
            return 1
        subprocess.run([args.adb, "shell", "mkdir", "-p", remote_spv], check=True)
        if args.gpu_shaders:
            spvs = sorted(Path(args.gpu_shaders).glob("*.spv"))
            if not spvs:
                print(f"Error: no .spv files in {args.gpu_shaders}", file=sys.stderr)
                return 1
            for spv in spvs:
                subprocess.run([args.adb, "push", str(spv), f"{remote_spv}/{spv.name}"], check=True,
                               stdout=subprocess.DEVNULL)
        failures = 0
        for exe in tests:
            remote = f"{remote_dir}/{exe.name}"
            subprocess.run([args.adb, "push", str(exe), remote], check=True, stdout=subprocess.DEVNULL)
            subprocess.run([args.adb, "shell", "chmod", "755", remote], check=True)
            result = subprocess.run([args.adb, "shell", f"cd {remote_dir} && ./{exe.name}; echo EXIT=$?"],
                                    capture_output=True, text=True)
            ok = "EXIT=0" in result.stdout
            failures += 0 if ok else 1
            tail = [l for l in result.stdout.splitlines() if l.strip()][-2:]
            print(f"[device] {exe.name}: {'PASS' if ok else 'FAIL'} | " + " | ".join(tail))
        subprocess.run([args.adb, "shell", "rm", "-rf", remote_dir], check=False)
        if failures:
            print(f"[build_android.py] {failures} test(s) failed on device", file=sys.stderr)
            return 1
        print("[build_android.py] All tests passed on device")
    return 0


if __name__ == "__main__":
    sys.exit(main())
