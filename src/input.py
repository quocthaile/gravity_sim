"""Generate the shared initial object data for simulation comparisons."""

import argparse
import csv
import math
import random
from pathlib import Path


DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "input" / "default_objects.csv"
DEFAULT_OBJECTS = (
    (600, 0, 0, 0, 0, 105, 1.0e20, 3344),
    (0, 0, 0, 0, 0, 0, 1.0e23, 5515),
)


def nonnegative_int(value):
    count = int(value)
    if count < 0:
        raise argparse.ArgumentTypeError("count must be non-negative")
    return count


def generate_orbiters(count, seed):
    rng = random.Random(seed)
    density_rng = random.Random(f"{seed}:density")
    central_mass = 1.0e23
    for _ in range(count):
        radius = rng.uniform(500.0, 1200.0)
        angle = rng.uniform(0.0, 2.0 * math.pi)
        tilt = rng.uniform(-0.15, 0.15)
        speed = math.sqrt(6.6743e-11 * central_mass / (radius * 1.0e6))
        mass = rng.uniform(1.0e18, 2.0e18)
        yield (
            radius * math.cos(angle),
            radius * tilt,
            radius * math.sin(angle),
            -math.sin(angle) * speed,
            0.0,
            math.cos(angle) * speed,
            mass,
            density_rng.uniform(0.1, 1.0),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=nonnegative_int, default=32,
                        help="number of random orbiters (default: 32)")
    parser.add_argument("--seed", type=int, default=123, help="random seed (default: 123)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="output CSV path (default: input/default_objects.csv)")
    args = parser.parse_args()

    with args.output.open("w", encoding="utf-8", newline="") as output:
        output.write("# posX,posY,posZ,velX,velY,velZ,mass,density\n")
        writer = csv.writer(output, lineterminator="\n")
        writer.writerows(DEFAULT_OBJECTS)
        writer.writerows(generate_orbiters(args.count, args.seed))
    print(f"Wrote {args.count + len(DEFAULT_OBJECTS)} objects to {args.output}")


if __name__ == "__main__":
    main()