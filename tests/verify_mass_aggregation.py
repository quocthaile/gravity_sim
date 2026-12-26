"""Run the GPU benchmark outside its directory and verify every expected case."""

import csv
import itertools
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def verify(executable):
    with tempfile.TemporaryDirectory() as temp:
        # Keep results out of both the source tree and existing benchmark runs.
        runtime = Path(temp) / executable.stem
        shutil.copytree(executable.parent / "shaders", runtime / "shaders")
        for file in [executable, *executable.parent.glob("*.dll")]:
            shutil.copy2(file, runtime)
        subprocess.run([runtime / executable.name], cwd=temp, check=True, timeout=120)

        reports = list((runtime / "numerical_error").glob(
            "run_*/mass_aggregation/mass_aggregation_summary.csv"
        ))
        if len(reports) != 1:
            raise RuntimeError(f"Expected one benchmark summary beside the executable, got {reports}")
        with reports[0].open(encoding="utf-8", newline="") as report:
            rows = list(csv.DictReader(report))

        expected = set(itertools.product(("uniform", "clustered", "disk"), (32, 128, 202), (1, 2, 3)))
        expected.add(("empty", 0, 1))
        passed = {
            (row["distribution"], int(row["object_count"]), int(row["repeat"]))
            for row in rows if row["status"] == "PASS"
        }
        if len(rows) != len(expected) or passed != expected:
            raise RuntimeError(f"Got {len(rows)} cases, missing passes {sorted(expected - passed)}")


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve(strict=True))
