import csv
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import DefaultDict, Dict, Tuple


@dataclass
class Position:
    x: float
    y: float
    z: float


Key = Tuple[float, int, int]
# Key = {timeIndex, step, objectIndex}


def format_float(value: float) -> str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.10f}"


def read_csv(filename: Path, positions: Dict[Key, Position]) -> bool:
    try:
        file = filename.open("r", encoding="utf-8", newline="")
    except OSError:
        print(f"Cannot open file: {filename}", file=sys.stderr)
        return False

    with file:
        reader = csv.reader(file)
        next(reader, None)

        for row in reader:
            if not row or all(cell == "" for cell in row):
                continue

            line = ",".join(row)
            if len(row) not in (6, 15):
                print(f"Invalid CSV line: {line}", file=sys.stderr)
                return False

            try:
                time_index = float(row[0])
                step = int(row[1])
                object_index = int(row[2])
                position = Position(float(row[3]), float(row[4]), float(row[5]))
            except ValueError:
                print(f"Invalid CSV line: {line}", file=sys.stderr)
                return False

            key = (time_index, step, object_index)

            if key in positions:
                print(
                    f"Duplicate timeIndex, step, objectIndex: {time_index}, {step}, {object_index}",
                    file=sys.stderr,
                )
                return False

            positions[key] = position

    return True


def main() -> int:
    baseline: Dict[Key, Position] = {}
    optimized: Dict[Key, Position] = {}

    base_dir = Path(__file__).resolve().parent.parent
    numerical_error_dir = base_dir / "numerical_error"
    baseline_path = numerical_error_dir / "baseline_positions.csv"
    optimized_path = numerical_error_dir / "optimized_positions.csv"
    if len(sys.argv) == 3:
        baseline_path = Path(sys.argv[1])
        optimized_path = Path(sys.argv[2])
    elif len(sys.argv) != 1:
        print("Usage: benchmark.py [baseline.csv optimized.csv]", file=sys.stderr)
        return 1

    if not read_csv(baseline_path, baseline) or not read_csv(optimized_path, optimized):
        return 1

    if not baseline or not optimized:
        print("Invalid CSV data.", file=sys.stderr)
        return 1

    if len(baseline) != len(optimized):
        print("Different number of samples", file=sys.stderr)
        return 1

    output_path = numerical_error_dir / "position_error.csv"
    try:
        out = output_path.open("w", encoding="utf-8", newline="")
    except OSError:
        print("Cannot create output file.", file=sys.stderr)
        return 1

    with out:
        out.write("time,step,object_id,dx,dy,dz,error,mape\n")
        error_by_time: DefaultDict[Tuple[float, int], Tuple[float, int]] = defaultdict(
            lambda: (0.0, 0)
        )
        total_squared_error = 0.0
        total_objects = 0

        print("time,step,object_id,dx,dy,dz,error,mape")

        for key, reference in sorted(baseline.items(), key=lambda item: item[0]):
            candidate = optimized.get(key)

            if candidate is None:
                print(
                    f"Lack optimized data at timeIndex={key[0]}, step={key[1]}, objectIndex={key[2]}",
                    file=sys.stderr,
                )
                return 1

            dx = reference.x - candidate.x
            dy = reference.y - candidate.y
            dz = reference.z - candidate.z

            squared_error = dx * dx + dy * dy + dz * dz

            dist = abs(math.sqrt(squared_error))
            reference_norm = math.sqrt(
                reference.x * reference.x + reference.y * reference.y + reference.z * reference.z
            )
            if reference_norm == 0.0:
                if dist == 0.0:
                    mape = math.nan
                else:
                    mape = math.inf
            else:
                mape = (dist / reference_norm) * 100.0

            line = (
                f"{format_float(key[0])},{key[1]},{key[2]},"
                f"{format_float(dx)},{format_float(dy)},{format_float(dz)},"
                f"{format_float(dist)},{format_float(mape)}"
            )
            out.write(f"{line}\n")
            print(line)

            total_squared_error += squared_error
            total_objects += 1

            sum_squared_error, count = error_by_time[(key[0], key[1])]
            error_by_time[(key[0], key[1])] = (sum_squared_error + squared_error, count + 1)

        print("RMSE tai tung moc thoi gian:")

        for (time_index, step), (sum_squared_error, count) in sorted(error_by_time.items()):
            rmse = math.sqrt(sum_squared_error / count)
            print(
                f"timeIndex = {format_float(time_index)}, step = {step}, RMSE = {format_float(rmse)}"
            )

        global_rmse = math.sqrt(total_squared_error / total_objects)
        print(f"\nSo mau da so sanh: {total_objects}")
        print(f"RMSE tong the = {format_float(global_rmse)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
