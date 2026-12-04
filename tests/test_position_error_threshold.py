import csv
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class PositionErrorThresholdTest(unittest.TestCase):
    def test_threshold_and_zero_reference(self):
        source = Path(__file__).resolve().parent.parent / "src" / "benchmark.py"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            script_dir = root / "src"
            output_dir = root / "numerical_error"
            script_dir.mkdir()
            output_dir.mkdir()
            script = script_dir / "benchmark.py"
            shutil.copyfile(source, script)

            baseline = output_dir / "baseline_positions.csv"
            optimized = output_dir / "optimized_positions.csv"
            header = "time,step,object_id,x,y,z\n"
            baseline.write_text(
                header
                + "0,0,0,10,0,0\n"
                + "0,0,1,3,4,0\n"
                + "0,0,2,10,0,0\n"
                + "0,0,3,0,0,0\n"
                + "0,0,4,0,0,0\n",
                encoding="utf-8",
            )
            optimized.write_text(
                header
                + "0,0,0,8,0,0\n"
                + "0,0,1,0,0,0\n"
                + "0,0,2,-1,0,0\n"
                + "0,0,3,0,0,0\n"
                + "0,0,4,1,0,0\n",
                encoding="utf-8",
            )

            result = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True,
                text=True,
                check=True,
            )
            with (output_dir / "position_error.csv").open(
                encoding="utf-8", newline=""
            ) as output:
                rows = list(csv.DictReader(output))

            self.assertEqual(len(rows), 5)
            self.assertEqual([float(row["error"]) for row in rows], [2, 5, 11, 0, 1])
            self.assertEqual(float(rows[0]["mape"]), 20.0)
            self.assertEqual(float(rows[1]["mape"]), 100.0)
            self.assertTrue(all(math.isnan(float(row["mape"])) for row in rows[2:]))
            expected_rmse = math.sqrt((4 + 25 + 121 + 0 + 1) / 5)
            self.assertIn(f"RMSE tong the = {expected_rmse:.10f}", result.stdout)


if __name__ == "__main__":
    unittest.main()
