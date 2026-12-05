import csv
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


HEADER = "time,step,object_id,px,py,pz,vx,vy,vz,ax,ay,az,fx,fy,fz,rms_radius\n"


class BenchmarkMetricsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        (root / "src").mkdir()
        self.output = root / "numerical_error"
        self.output.mkdir()
        self.script = root / "src" / "benchmark.py"
        source = Path(__file__).resolve().parent.parent / "src" / "benchmark.py"
        shutil.copyfile(source, self.script)
        self.baseline = self.output / "baseline.csv"
        self.optimized = self.output / "optimized.csv"

    def run_benchmark(self):
        return subprocess.run(
            [sys.executable, str(self.script), str(self.baseline), str(self.optimized)],
            capture_output=True,
            text=True,
        )

    def run_benchmark_auto(self):
        return subprocess.run(
            [sys.executable, str(self.script)],
            capture_output=True,
            text=True,
        )

    def result_directories(self):
        return sorted(self.output.glob("run_*"))

    def latest_result_directory(self):
        directories = self.result_directories()
        self.assertTrue(directories)
        return directories[-1]

    def read_rows(self, name):
        with (self.latest_result_directory() / name).open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    def test_all_quantities_and_time_summaries(self):
        self.baseline.write_text(
            HEADER
            + "0,0,0,10,0,0,2,0,0,2,0,0,1e-20,0,0,5\n"
            + "0,0,1,0,0,0,0,0,0,4,0,0,2e-20,0,0,5\n"
            + "1,1,0,4,0,0,5,0,0,1,0,0,1e-20,0,0,3\n",
            encoding="utf-8",
        )
        self.optimized.write_text(
            HEADER
            + "0,0,0,8,0,0,1,0,0,-2,0,0,0,0,0,5\n"
            + "0,0,1,1,0,0,1,0,0,2,0,0,1e-20,0,0,5\n"
            + "1,1,0,3,0,0,5,0,0,1,0,0,1e-20,0,0,3\n",
            encoding="utf-8",
        )
        result = self.run_benchmark()
        self.assertEqual(result.returncode, 0, result.stderr)
        result_dir = self.latest_result_directory()
        expected_files = {
            "position_error.csv", "acceleration_error.csv", "gravity_force_error.csv",
            "velocity_error.csv", "summary_error.csv",
        }
        self.assertEqual({path.name for path in result_dir.glob("*.csv")}, expected_files)

        acceleration = self.read_rows("acceleration_error.csv")
        self.assertEqual([float(row["error"]) for row in acceleration], [4, 2, 0])
        self.assertEqual(float(acceleration[0]["mape"]), 200)
        self.assertEqual(float(acceleration[0]["relative_error"]), 2)
        self.assertAlmostEqual(float(acceleration[0]["rmse"]), math.sqrt(10))
        self.assertEqual(float(acceleration[0]["max_absolute_error"]), 4)
        self.assertEqual(float(acceleration[0]["mean_absolute_error"]), 3)
        self.assertEqual(float(acceleration[0]["mean_absolute_percentage_error"]), 125)
        self.assertEqual(float(acceleration[2]["rmse"]), 0)

        forces = self.read_rows("gravity_force_error.csv")
        self.assertEqual(float(forces[0]["error"]), 1e-20)
        self.assertEqual(float(forces[0]["mean_absolute_error"]), 1e-20)
        velocity = self.read_rows("velocity_error.csv")
        self.assertEqual(float(velocity[0]["error"]), 1)
        self.assertTrue(math.isnan(float(velocity[1]["relative_error"])))
        position = self.read_rows("position_error.csv")
        self.assertEqual(float(position[0]["mape"]), 20)
        self.assertTrue(math.isnan(float(position[1]["mape"])))

        summary = self.read_rows("summary_error.csv")
        self.assertEqual(len(summary), 12)
        position_t0 = next(row for row in summary if row["quantity"] == "position" and row["time"] == "0")
        self.assertAlmostEqual(float(position_t0["rmse"]), math.sqrt(2.5))
        self.assertEqual(float(position_t0["max_absolute_error"]), 2)
        self.assertEqual(float(position_t0["mean_absolute_error"]), 1.5)
        self.assertTrue(math.isnan(float(position_t0["mean_absolute_percentage_error"])))
        self.assertAlmostEqual(float(position_t0["nrmse"]), math.sqrt(2.5) / 5 * 100)
        self.assertEqual(float(position_t0["mean_relative_error"]), 0.2)
        self.assertEqual(position_t0["samples"], "2")
        self.assertEqual(position_t0["mape_samples"], "0")
        self.assertEqual(position_t0["relative_error_samples"], "1")
        position_t1 = next(
            row for row in summary if row["quantity"] == "position" and row["time"] == "1"
        )
        self.assertAlmostEqual(float(position_t1["nrmse"]), 20)
        overall = next(row for row in summary if row["quantity"] == "acceleration" and row["time"] == "all")
        self.assertEqual(overall["samples"], "3")
        self.assertAlmostEqual(float(overall["rmse"]), math.sqrt(20 / 3))

    def test_legacy_and_full_formats_cannot_be_mixed(self):
        self.baseline.write_text("time,step,object_id,x,y,z\n0,0,0,1,0,0\n", encoding="utf-8")
        self.optimized.write_text(
            HEADER + "0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,1\n", encoding="utf-8"
        )
        result = self.run_benchmark()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("formats differ", result.stderr)
        self.assertFalse(self.result_directories())

    def test_position_only_requires_rms_radius_for_nrmse(self):
        header = "time,step,object_id,x,y,z\n"
        self.baseline.write_text(
            header + "0,0,0,1,0,0\n0,0,1,0,0,0\n", encoding="utf-8"
        )
        self.optimized.write_text(
            header + "0,0,0,-1,0,0\n0,0,1,0,0,0\n", encoding="utf-8"
        )
        result = self.run_benchmark()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("other quantities cannot be compared", result.stderr)
        self.assertIn("must include rms_radius", result.stderr)
        self.assertFalse(self.result_directories())

    def test_mismatched_keys_are_rejected_before_outputs_are_written(self):
        self.baseline.write_text(
            HEADER + "0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,1\n", encoding="utf-8"
        )
        self.optimized.write_text(
            HEADER + "0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,1\n", encoding="utf-8"
        )
        result = self.run_benchmark()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Lack optimized data", result.stderr)
        self.assertFalse(self.result_directories())

    def test_reordered_trajectory_header_is_rejected(self):
        self.baseline.write_text(HEADER.replace("vx,vy,vz", "ax,ay,az", 1), encoding="utf-8")
        self.optimized.write_text(HEADER, encoding="utf-8")
        result = self.run_benchmark()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Invalid trajectory CSV header", result.stderr)
        self.assertFalse(self.result_directories())

    def test_non_finite_input_is_rejected(self):
        self.baseline.write_text(
            HEADER + "0,0,0,1,0,0,0,0,0,nan,0,0,0,0,0,1\n", encoding="utf-8"
        )
        self.optimized.write_text(
            HEADER + "0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,1\n", encoding="utf-8"
        )
        result = self.run_benchmark()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Invalid CSV line", result.stderr)
        self.assertFalse(self.result_directories())

    def test_auto_selects_latest_shared_input_number_and_keeps_run_outputs(self):
        for number, optimized_x in ((1, 9), (2, 7)):
            (self.output / f"baseline_accuracy_{number}.csv").write_text(
                HEADER + "0,0,0,10,0,0,0,0,0,0,0,0,0,0,0,5\n",
                encoding="utf-8",
            )
            (self.output / f"optimized_accuracy_{number}.csv").write_text(
                HEADER
                + f"0,0,0,{optimized_x},0,0,0,0,0,0,0,0,0,0,0,5\n",
                encoding="utf-8",
            )
        (self.output / "baseline_accuracy_3.csv").write_text(
            (self.output / "baseline_accuracy_2.csv").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (self.output / "optimized_accuracy_4.csv").write_text(
            (self.output / "optimized_accuracy_1.csv").read_text(encoding="utf-8"),
            encoding="utf-8",
        )

        result = self.run_benchmark_auto()
        self.assertEqual(result.returncode, 0, result.stderr)
        first_result_dir = self.latest_result_directory()
        position = self.read_rows("position_error.csv")
        self.assertEqual(float(position[0]["error"]), 3)
        self.assertEqual(
            {path.name for path in first_result_dir.glob("*.csv")},
            {
                "position_error.csv", "acceleration_error.csv", "gravity_force_error.csv",
                "velocity_error.csv", "summary_error.csv",
            },
        )

        result = self.run_benchmark_auto()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.result_directories()), 2)


if __name__ == "__main__":
    unittest.main()
