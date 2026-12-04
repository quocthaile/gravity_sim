import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


path = Path(__file__).resolve().parent.parent / "src" / "benchmark.py"
spec = importlib.util.spec_from_file_location("benchmark_rms_test", path)
benchmark = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = benchmark
spec.loader.exec_module(benchmark)


class BenchmarkRmsCsvTest(unittest.TestCase):
    def test_reads_new_and_old_trajectory_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.csv"
            for extra in ([], ["rms_radius"]):
                with path.open("w", encoding="utf-8", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(benchmark.TRAJECTORY_HEADER + extra)
                    writer.writerow([0, 0, 0] + list(range(12)) + ([2.5] if extra else []))
                samples = {}
                self.assertTrue(benchmark.read_csv(path, samples))
                sample = samples[(0.0, 0, 0)]
                self.assertEqual(sample.velocity.x, 3)
                self.assertEqual(sample.gravity_force.z, 11)
                self.assertEqual(sample.rms_radius, 2.5 if extra else None)

    def test_rejects_nonfinite_rms(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.csv"
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(benchmark.TRAJECTORY_HEADER + ["rms_radius"])
                writer.writerow([0, 0, 0] + [0] * 12 + ["nan"])
            self.assertFalse(benchmark.read_csv(path, {}))


if __name__ == "__main__":
    unittest.main()
