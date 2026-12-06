import csv
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parent.parent / "src" / "input.py"


class InputGeneratorTest(unittest.TestCase):
    def test_default_orbiters_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "objects.csv"
            command = [sys.executable, str(SCRIPT), "--output", str(output)]
            subprocess.run(command, check=True, capture_output=True, text=True)
            first = output.read_bytes()
            subprocess.run(command, check=True, capture_output=True, text=True)
            self.assertEqual(output.read_bytes(), first)

            with output.open(encoding="utf-8", newline="") as file:
                self.assertEqual(file.readline().strip(),
                                 "# posX,posY,posZ,velX,velY,velZ,mass,density")
                rows = [[float(value) for value in row] for row in csv.reader(file)]

            self.assertEqual(len(rows), 34)
            self.assertEqual(rows[:2], [
                [3844, 0, 0, 0, 0, 228, 7.34767309e22, 3344],
                [0, 0, 0, 0, 0, 0, 5.97219e24, 5515],
            ])
            self.assertEqual(rows[3][:7], [
                -4194.332588345978, -216.72821694581518, -970.8623548467605,
                53.96221660497902, 0.0, -233.1282931259318, 4.798275277691877e22,
            ])
            self.assertGreater(len({row[7] for row in rows[2:]}), 1)
            for x, y, z, vx, vy, vz, mass, density in rows[2:]:
                radius = math.hypot(x, z)
                self.assertTrue(4000 <= radius <= 12000)
                self.assertLessEqual(abs(y), 0.15 * radius)
                self.assertTrue(120 <= math.hypot(vx, vz) <= 260)
                self.assertAlmostEqual(x * vx + z * vz, 0, delta=1e-8)
                self.assertEqual(vy, 0)
                self.assertTrue(1e20 <= mass <= 3e23)
                self.assertTrue(600 <= density <= 6000)

    def test_count_seed_and_invalid_count(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "objects.csv"
            base = [sys.executable, str(SCRIPT), "--output", str(output)]
            subprocess.run(base + ["--count", "1"], check=True, capture_output=True)
            first = output.read_bytes()
            subprocess.run(base + ["--count", "1", "--seed", "124"],
                           check=True, capture_output=True)
            self.assertNotEqual(output.read_bytes(), first)
            subprocess.run(base + ["--count", "0"], check=True, capture_output=True)
            self.assertEqual(len(output.read_text(encoding="utf-8").splitlines()), 3)
            before = output.read_bytes()
            result = subprocess.run(base + ["--count", "-1"], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(output.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
