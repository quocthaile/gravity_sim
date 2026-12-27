"""Generate the shared initial object data for simulation comparisons."""

import argparse
import csv
import math
import random
from pathlib import Path


DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "input" / "default_objects.csv"
DEFAULT_OBJECTS = (
    (3000, 0, 0, 0, 0, 228, 7.34767309e22, 3344, 1.0, 0.0, 0.0),
    (0, 0, 0, 0, 0, 0, 5.97219e24, 5515, 1.0, 0.0, 0.0),
)


def nonnegative_int(value):
    count = int(value)
    if count < 0:
        raise argparse.ArgumentTypeError("count must be non-negative")
    return count


def generate_orbiters(count, seed):
    rng = random.Random(seed)
    density_rng = random.Random(f"{seed}:density")
    central_mass = DEFAULT_OBJECTS[1][6]
    for i in range(count):
        radius = rng.uniform(1200.0, 3600.0)
        angle = rng.uniform(0.0, 2.0 * math.pi)
        tilt = rng.uniform(-0.15, 0.15)
        speed = math.sqrt(6.6743e-11 * central_mass / (radius * 1.0e6))
        mass = rng.uniform(1.0e20, 3.0e23)
        yield (
            radius * math.cos(angle),
            radius * tilt,
            radius * math.sin(angle),
            -math.sin(angle) * speed,
            0.0,
            math.cos(angle) * speed,
            mass,
            density_rng.uniform(600.0, 6000.0),
            0.2 + 0.8 * ((i * 7) % 5) / 4.0,   # red
            0.2 + 0.8 * ((i * 11) % 5) / 4.0,  # green
            0.2 + 0.8 * ((i * 13) % 5) / 4.0,  # blue
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=nonnegative_int, default=30,
                        help="number of random orbiters (default: 32)")
    parser.add_argument("--seed", type=int, default=123, help="random seed (default: 123)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="output CSV path (default: input/default_objects.csv)")
    args = parser.parse_args()

    with args.output.open("w", encoding="utf-8", newline="") as output:
        output.write("# posX,posY,posZ,velX,velY,velZ,mass,density,red,green,blue\n")
        writer = csv.writer(output, lineterminator="\n")
        writer.writerows(DEFAULT_OBJECTS)
        writer.writerows(generate_orbiters(args.count, args.seed))
    print(f"Wrote {args.count + len(DEFAULT_OBJECTS)} objects to {args.output}")


if __name__ == "__main__":
    main()