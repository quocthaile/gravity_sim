import csv
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, DefaultDict, Dict, List, Optional, Tuple, Union


@dataclass
class Position:
    x: float
    y: float
    z: float


@dataclass
class Sample:
    position: Position
    velocity: Optional[Position] = None
    acceleration: Optional[Position] = None
    gravity_force: Optional[Position] = None
    rms_radius: Optional[float] = None


@dataclass
class ErrorSample:
    dx: float
    dy: float
    dz: float
    error: float
    squared_error: float
    mape: float
    relative_error: float


Key = Tuple[float, int, int]
# Key = {timeIndex, step, objectIndex}
SummaryRow = Tuple[
    str, str, Union[int, str], int, float, float, float, float, float, float, int, int
]
TRAJECTORY_HEADER = [
    "time", "step", "object_id", "px", "py", "pz", "vx", "vy", "vz",
    "ax", "ay", "az", "fx", "fy", "fz",
]
QUANTITY_SELECTORS: Dict[str, Callable[[Sample], Optional[Position]]] = {
    "position": lambda sample: sample.position,
    "acceleration": lambda sample: sample.acceleration,
    "gravity_force": lambda sample: sample.gravity_force,
    "velocity": lambda sample: sample.velocity,
}


def format_float(value: float) -> str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.17g}"


def format_metric(value: float) -> str:
    return f"{value:.17g}"


def read_csv(filename: Path, samples: Dict[Key, Sample]) -> bool:
    try:
        file = filename.open("r", encoding="utf-8", newline="")
    except OSError:
        print(f"Cannot open file: {filename}", file=sys.stderr)
        return False

    with file:
        reader = csv.reader(file)
        header = next(reader, None)
        if header is None or len(header) not in (6, 15, 16):
            print(f"Invalid CSV header: {filename}", file=sys.stderr)
            return False
        if len(header) in (15, 16) and header not in (
            TRAJECTORY_HEADER, TRAJECTORY_HEADER + ["rms_radius"]
        ):
            print(f"Invalid trajectory CSV header: {filename}", file=sys.stderr)
            return False

        for row in reader:
            if not row or all(cell == "" for cell in row):
                continue

            line = ",".join(row)
            if len(row) != len(header):
                print(f"Invalid CSV line: {line}", file=sys.stderr)
                return False

            try:
                time_index = float(row[0])
                step = int(row[1])
                object_index = int(row[2])
                values = [float(value) for value in row[3:]]
                if not math.isfinite(time_index) or not all(math.isfinite(value) for value in values):
                    raise ValueError("Non-finite CSV value")
                position = Position(*values[0:3])
                rms_radius = values[12] if len(row) == 16 else None
                if rms_radius is not None and rms_radius < 0.0:
                    raise ValueError("Negative RMS radius")
                sample = Sample(position, rms_radius=rms_radius)
                if len(row) in (15, 16):
                    sample.velocity = Position(*values[3:6])
                    sample.acceleration = Position(*values[6:9])
                    sample.gravity_force = Position(*values[9:12])
            except ValueError:
                print(f"Invalid CSV line: {line}", file=sys.stderr)
                return False

            key = (time_index, step, object_index)

            if key in samples:
                print(
                    f"Duplicate timeIndex, step, objectIndex: {time_index}, {step}, {object_index}",
                    file=sys.stderr,
                )
                return False

            samples[key] = sample

    return True


def calculate_relative_error(error: float, reference_norm: float) -> float:
    return error / reference_norm if reference_norm > 0.0 else math.nan


def calculate_absolute_percentage_error(
    relative_error: float, reference_norm: float, error: float, quantity: str
) -> float:
    if reference_norm > 0.0 and (quantity != "position" or reference_norm >= error):
        return relative_error * 100.0
    return math.nan


def calculate_error(reference: Position, candidate: Position, quantity: str) -> ErrorSample:
    dx = reference.x - candidate.x
    dy = reference.y - candidate.y
    dz = reference.z - candidate.z
    squared_error = dx * dx + dy * dy + dz * dz
    error = math.sqrt(squared_error)
    reference_norm = math.sqrt(
        reference.x * reference.x + reference.y * reference.y + reference.z * reference.z
    )
    relative_error = calculate_relative_error(error, reference_norm)
    mape = calculate_absolute_percentage_error(relative_error, reference_norm, error, quantity)
    return ErrorSample(dx, dy, dz, error, squared_error, mape, relative_error)


def calculate_rmse(errors: List[ErrorSample]) -> float:
    return math.sqrt(sum(sample.squared_error for sample in errors) / len(errors))


def calculate_nrmse(errors: List[ErrorSample], baseline_rms_radius: float) -> float:
    return calculate_rmse(errors) / baseline_rms_radius * 100.0


def calculate_max_absolute_error(errors: List[ErrorSample]) -> float:
    return max(sample.error for sample in errors)


def calculate_mean_absolute_error(errors: List[ErrorSample]) -> float:
    return sum(sample.error for sample in errors) / len(errors)


def calculate_mean_absolute_percentage_error(percentages: List[float]) -> float:
    return sum(percentages) / len(percentages) if percentages else math.nan


def calculate_mean_relative_error(relative_errors: List[float]) -> float:
    return sum(relative_errors) / len(relative_errors) if relative_errors else math.nan


def summarize(
    errors: List[ErrorSample], include_mape: bool = True
) -> Tuple[float, float, float, float, float, int, int]:
    percentages = (
        [sample.mape for sample in errors if not math.isnan(sample.mape)]
        if include_mape else []
    )
    relative_errors = [
        sample.relative_error for sample in errors if not math.isnan(sample.relative_error)
    ]
    return (
        calculate_rmse(errors),
        calculate_max_absolute_error(errors),
        calculate_mean_absolute_error(errors),
        calculate_mean_absolute_percentage_error(percentages),
        calculate_mean_relative_error(relative_errors),
        len(percentages),
        len(relative_errors),
    )


def write_quantity_results(
    numerical_error_dir: Path,
    baseline: Dict[Key, Sample],
    optimized: Dict[Key, Sample],
    quantity: str,
    select_quantity: Callable[[Sample], Optional[Position]],
    baseline_rms_radius: Optional[float],
) -> List[SummaryRow]:
    by_time: DefaultDict[Tuple[float, int], List[ErrorSample]] = defaultdict(list)
    rows: List[Tuple[Key, ErrorSample]] = []
    for key, reference in sorted(baseline.items()):
        reference_value = select_quantity(reference)
        candidate_value = select_quantity(optimized[key])
        if reference_value is None or candidate_value is None:
            raise ValueError(f"Missing {quantity} data at {key}")
        error = calculate_error(reference_value, candidate_value, quantity)
        rows.append((key, error))
        by_time[(key[0], key[1])].append(error)

    time_stats = {
        key: summarize(errors, include_mape=quantity != "position")
        for key, errors in by_time.items()
    }
    header = (
        "time,step,object_id,dx,dy,dz,error,mape,relative_error,"
        "rmse,nrmse,max_absolute_error,mean_absolute_error,mean_absolute_percentage_error"
    )
    with (numerical_error_dir / f"{quantity}_error.csv").open(
        "w", encoding="utf-8", newline=""
    ) as out:
        out.write(header + "\n")
        if quantity == "position":
            print("time,step,object_id,dx,dy,dz,error,mape")
        for key, sample in rows:
            format_value = format_float if quantity == "position" else format_metric
            original_line = (
                f"{format_value(key[0])},{key[1]},{key[2]},"
                f"{format_value(sample.dx)},{format_value(sample.dy)},{format_value(sample.dz)},"
                f"{format_value(sample.error)},{format_value(sample.mape)}"
            )
            stats = time_stats[(key[0], key[1])]
            nrmse = (
                calculate_nrmse(by_time[(key[0], key[1])], baseline_rms_radius)
                if quantity == "position" and baseline_rms_radius is not None
                else math.nan
            )
            out.write(
                original_line + "," + format_metric(sample.relative_error) + ","
                + ",".join(
                    format_metric(value) for value in (stats[0], nrmse, *stats[1:4])
                ) + "\n"
            )
            if quantity == "position":
                print(original_line)

    summary_rows: List[SummaryRow] = []
    if quantity == "position":
        print("RMSE va NRMSE tai tung moc thoi gian:")
    for (time_index, step), stats in sorted(time_stats.items()):
        nrmse = (
            calculate_nrmse(by_time[(time_index, step)], baseline_rms_radius)
            if quantity == "position" and baseline_rms_radius is not None
            else math.nan
        )
        summary_rows.append(
            (
                quantity, format_metric(time_index), step, len(by_time[(time_index, step)]),
                stats[0], nrmse, *stats[1:],
            )
        )
        if quantity == "position":
            print(
                f"timeIndex = {format_float(time_index)}, step = {step}, "
                f"RMSE = {format_float(stats[0])}, NRMSE = {format_float(nrmse)}%"
            )
    overall = summarize(
        [error for _, error in rows], include_mape=quantity != "position"
    )
    overall_nrmse = (
        calculate_nrmse([error for _, error in rows], baseline_rms_radius)
        if quantity == "position" and baseline_rms_radius is not None
        else math.nan
    )
    summary_rows.append(
        (quantity, "all", "all", len(rows), overall[0], overall_nrmse, *overall[1:])
    )
    if quantity == "position":
        print(f"\nSo mau da so sanh: {len(rows)}")
        print(
            f"RMSE tong the = {format_float(overall[0])}, "
            f"NRMSE tong the = {format_float(overall_nrmse)}%"
        )
    return summary_rows


def get_baseline_rms_radius(baseline: Dict[Key, Sample]) -> float:
    initial_radii = [
        sample.rms_radius
        for (time_index, step, _), sample in baseline.items()
        if time_index == 0.0 and step == 0
    ]
    if not initial_radii:
        raise ValueError(
            "Baseline CSV must include rms_radius at time=0, step=0 to calculate position NRMSE"
        )

    baseline_rms_radius = initial_radii[0]
    if baseline_rms_radius is None or any(radius is None for radius in initial_radii):
        raise ValueError(
            "Baseline CSV must include rms_radius at time=0, step=0 to calculate position NRMSE"
        )
    if baseline_rms_radius <= 0.0:
        raise ValueError("Baseline RMS radius at time=0 must be greater than zero")
    if any(radius != baseline_rms_radius for radius in initial_radii):
        raise ValueError("Inconsistent baseline rms_radius values at time=0, step=0")
    return baseline_rms_radius


def find_latest_input_pair(numerical_error_dir: Path) -> Tuple[Path, Path]:
    numbered_files: Dict[str, Dict[int, Path]] = {
        "baseline_accuracy": {},
        "optimized_accuracy": {},
    }
    for prefix, files in numbered_files.items():
        pattern = re.compile(rf"{re.escape(prefix)}_(\d+)\.csv")
        for path in numerical_error_dir.glob(f"{prefix}_*.csv"):
            match = pattern.fullmatch(path.name)
            if match:
                files[int(match.group(1))] = path

    shared_numbers = (
        numbered_files["baseline_accuracy"].keys()
        & numbered_files["optimized_accuracy"].keys()
    )
    if not shared_numbers:
        raise FileNotFoundError(
            "No matching baseline_accuracy_<number>.csv and "
            f"optimized_accuracy_<number>.csv files found in {numerical_error_dir}"
        )

    number = max(shared_numbers)
    return (
        numbered_files["baseline_accuracy"][number],
        numbered_files["optimized_accuracy"][number],
    )


def create_run_directory(numerical_error_dir: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    base_name = f"run_{timestamp}"
    suffix = 0
    while True:
        directory_name = base_name if suffix == 0 else f"{base_name}_{suffix}"
        run_dir = numerical_error_dir / directory_name
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            return run_dir
        except FileExistsError:
            suffix += 1


def write_results(
    numerical_error_dir: Path,
    baseline: Dict[Key, Sample],
    optimized: Dict[Key, Sample],
    quantities: Tuple[str, ...],
) -> Path:
    baseline_rms_radius = (
        get_baseline_rms_radius(baseline) if "position" in quantities else None
    )
    run_dir = create_run_directory(numerical_error_dir)
    summary_rows = []
    for quantity in quantities:
        summary_rows.extend(
            write_quantity_results(
                run_dir, baseline, optimized, quantity,
                QUANTITY_SELECTORS[quantity], baseline_rms_radius,
            )
        )

    with (run_dir / "summary_error.csv").open(
        "w", encoding="utf-8", newline=""
    ) as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "quantity", "time", "step", "samples", "rmse", "nrmse",
                "max_absolute_error", "mean_absolute_error",
                "mean_absolute_percentage_error", "mean_relative_error", "mape_samples",
                "relative_error_samples",
            ]
        )
        for (quantity, time, step, count, rmse, nrmse, maximum, mean, mape, relative,
             mape_count, relative_count) in summary_rows:
            writer.writerow(
                [
                    quantity, time, step, count, format_metric(rmse), format_metric(nrmse),
                    format_metric(maximum), format_metric(mean), format_metric(mape),
                    format_metric(relative), mape_count, relative_count,
                ]
            )
    return run_dir


def main() -> int:
    baseline: Dict[Key, Sample] = {}
    optimized: Dict[Key, Sample] = {}

    base_dir = Path(__file__).resolve().parent.parent
    numerical_error_dir = base_dir / "numerical_error"
    if len(sys.argv) == 1:
        try:
            baseline_path, optimized_path = find_latest_input_pair(numerical_error_dir)
        except FileNotFoundError as error:
            print(error, file=sys.stderr)
            return 1
    elif len(sys.argv) == 3:
        baseline_path = Path(sys.argv[1])
        optimized_path = Path(sys.argv[2])
    else:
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

    for key in baseline:
        if key not in optimized:
            print(
                f"Lack optimized data at timeIndex={key[0]}, step={key[1]}, objectIndex={key[2]}",
                file=sys.stderr,
            )
            return 1

    baseline_full = next(iter(baseline.values())).velocity is not None
    optimized_full = next(iter(optimized.values())).velocity is not None
    if baseline_full != optimized_full:
        print("Baseline and optimized CSV formats differ.", file=sys.stderr)
        return 1
    quantities = tuple(QUANTITY_SELECTORS) if baseline_full else ("position",)
    if not baseline_full:
        print("Position-only CSV: other quantities cannot be compared.", file=sys.stderr)
    try:
        run_dir = write_results(numerical_error_dir, baseline, optimized, quantities)
        print(f"Benchmark results saved to: {run_dir}")
    except (OSError, ValueError) as error:
        print(f"Cannot write benchmark results: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
