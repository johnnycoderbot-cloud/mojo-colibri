#!/usr/bin/env python3
"""Build the best native Colibri backend available on this operating system."""

from __future__ import annotations

import argparse
import os
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "c"))

from hardware import discover_hardware, select_backend


def make_program():
    discovered = shutil.which("make") or shutil.which("mingw32-make")
    if discovered:
        return discovered
    for candidate in (Path(r"C:\msys64\usr\bin\make.exe"),
                      Path(r"C:\msys64\ucrt64\bin\mingw32-make.exe")):
        if candidate.is_file():
            return str(candidate)
    return None


def find_tool(name):
    discovered = shutil.which(name)
    if discovered:
        return discovered
    if platform.system() == "Windows":
        candidate = Path(r"C:\msys64\ucrt64\bin") / f"{name}.exe"
        if candidate.is_file():
            return str(candidate)
    return None


def build_environment():
    env = dict(os.environ)
    if platform.system() == "Windows":
        prefixes = [r"C:\msys64\ucrt64\bin", r"C:\msys64\usr\bin"]
        env["PATH"] = os.pathsep.join(prefixes + [env.get("PATH", "")])
    return env


def build_command(backend):
    make = make_program()
    if not make:
        raise RuntimeError("make is missing (Windows: install MSYS2 UCRT64; macOS: install Xcode command-line tools; Linux: install build-essential)")
    olmoe_target = "olmoe.exe" if platform.system() == "Windows" else "olmoe"
    command = [make, "-C", str(ROOT / "c"), "glm", olmoe_target, "ARCH=native"]
    if platform.system() == "Windows":
        compiler = find_tool("gcc")
        if not compiler:
            raise RuntimeError("native MinGW GCC is missing; install the MSYS2 UCRT64 GCC package")
        command.append(f"CC={Path(compiler).as_posix()}")
    if backend == "metal":
        command.append("METAL=1")
    elif backend == "vulkan":
        glslang = find_tool("glslangValidator")
        if not glslang:
            raise RuntimeError("glslangValidator is missing; install the Vulkan SDK or glslang package")
        command.extend(["VULKAN=1", f"GLSLANG={Path(glslang).as_posix()}"])
        sdk = os.environ.get("VULKAN_SDK")
        if platform.system() == "Windows":
            ucrt = Path(r"C:\msys64\ucrt64")
            if (ucrt / "include" / "vulkan" / "vulkan.h").is_file():
                command.extend([f"VULKAN_CFLAGS=-I{(ucrt / 'include').as_posix()}",
                                f"VULKAN_LDFLAGS={(ucrt / 'lib' / 'libvulkan-1.dll.a').as_posix()}"])
            elif sdk:
                command.extend([f"VULKAN_CFLAGS=-I{(Path(sdk) / 'Include').as_posix()}",
                                f"VULKAN_LDFLAGS=-L{(Path(sdk) / 'Lib').as_posix()} -lvulkan-1"])
            else:
                command.append("VULKAN_LDFLAGS=-lvulkan-1")
    elif backend == "openvino":
        command.append("OPENVINO=1")
        prefix = os.environ.get("OPENVINO_ROOT")
        if prefix:
            root = Path(prefix)
            command.extend([f"OPENVINO_CFLAGS=-I{root / 'runtime' / 'include'}",
                            f"OPENVINO_LDFLAGS=-L{root / 'runtime' / 'lib'} -lopenvino -lstdc++"])
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("auto", "cpu", "vulkan", "openvino", "metal"),
                        default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    inventory = discover_hardware()
    # This chooses the ideal source backend. The finished binary advertises its
    # compiled capabilities and the launcher verifies them again before use.
    selection = select_backend(inventory, {"cpu": True, "vulkan": True,
                                           "openvino": True, "metal": True,
                                           "cuda": False}, args.backend)
    command = build_command(selection["backend"])
    print(f"native build: {selection['backend']} · {selection['reason']}")
    print("command:", " ".join(shlex.quote(part) for part in command))
    if args.dry_run:
        return 0
    return subprocess.call(command, cwd=ROOT, env=build_environment())


if __name__ == "__main__":
    raise SystemExit(main())
