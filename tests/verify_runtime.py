"""Check the staged shader sets and inputs against each simulation's own source tree."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
GRID = {"grid.vert", "grid.frag"}
GPU = GRID | {"grid.comp", "objects.vert", "objects.frag", "integrate.comp"}
OCTREE = {"bounding_box.comp", "build_octree.comp", "mass_aggregation.comp"}
SCENE = {"default_objects.csv"}
TARGETS = {
    "baseline": (SRC / "baseline", set(), SCENE),  # Both shaders are embedded in C++.
    "cpu_hotpath_gpu_memory": (
        SRC / "cpu_hotpath_gpu_memory", GPU | {"nbody.comp"}, SCENE,
    ),
    "mass_aggregation": (SRC, GPU | OCTREE | {"barnes_hut.comp", "collision.comp"}, SCENE),
    "mass_aggregation_benchmark": (SRC, OCTREE, set()),
}


def check_files(source, staged, expected):
    actual = {path.name for path in staged.iterdir()} if staged.exists() else set()
    if actual != expected:
        raise ValueError(
            f"{staged} missing {sorted(expected - actual)}, unexpected {sorted(actual - expected)}"
        )
    for name in sorted(expected):
        if (staged / name).read_bytes() != (source / name).read_bytes():
            raise ValueError(f"{staged / name} differs from {source / name}")


def validate_shaders(validator, directory, shaders):
    for name in sorted(shaders):
        shader = directory / name
        if shader.suffix == ".comp":
            subprocess.run([validator, shader], check=True)
        elif shader.suffix == ".vert":
            subprocess.run([validator, "-l", shader, shader.with_suffix(".frag")], check=True)


def check_config(directory, validator):
    for target, (source, shaders, inputs) in TARGETS.items():
        runtime = directory / target
        executable = runtime / (target + ".exe" if os.name == "nt" else target)
        if not executable.is_file():
            raise FileNotFoundError(f"Missing executable {executable}")
        check_files(source / "shaders", runtime / "shaders", shaders)
        check_files(source / "input", runtime / "input", inputs)
        if validator:
            validate_shaders(validator, runtime / "shaders", shaders)
        print(f"{directory.name}/{target} OK ({len(shaders)} shaders, {len(inputs)} inputs)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build" / "msvc-vs2026")
    parser.add_argument("--config", nargs="+", default=["Release", "Debug", "RelWithDebInfo"])
    parser.add_argument("--validator", default=shutil.which("glslangValidator"),
                        help="path to glslangValidator (auto-detected on PATH)")
    args = parser.parse_args()
    if not args.validator:
        print("glslangValidator unavailable, skipping GLSL compilation and linking.")
    try:
        for config in args.config:
            check_config(args.build_dir / "bin" / config, args.validator)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Runtime verification failed: {error}\n")


if __name__ == "__main__":
    main()
