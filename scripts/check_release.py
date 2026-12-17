"""Verify manuscript checkpoint and CER tables with the Python standard library."""
import csv
from decimal import Decimal
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parents[1]


def read_table(name):
    with (ROOT / "results" / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))[1:]


def main():
    checkpoints = {row[0]: row[2] for row in read_table("table_a1.csv")}
    runs = read_table("table_a2.csv")
    summary = read_table("table_05.csv")
    for column, model in enumerate(("A1-T", "Full"), start=1):
        scores = []
        for name, seed, step, *values in runs:
            if name == model:
                if step.replace(",", "") != checkpoints[f"{name} / {seed}"].replace(",", ""):
                    raise ValueError(f"Checkpoint mismatch for {name} / {seed}")
                row = list(map(Decimal, values))
                scores.append([*row, mean(row)])
        if len(scores) != 3:
            raise ValueError(f"Expected three runs for {model}")
        for values, row in zip(zip(*scores), summary, strict=True):
            reported_mean, reported_sd = map(Decimal, row[column].split(" ± "))
            # The per-seed inputs and summaries are displayed to two decimals.
            if abs(mean(values) - reported_mean) > Decimal(".01"):
                raise ValueError(f"Mean CER mismatch for {model}, {row[0]}")
            if abs(stdev(values) - reported_sd) > Decimal(".011"):
                raise ValueError(f"Sample SD mismatch for {model}, {row[0]}")
    print("Verified six selected checkpoints and three-seed CER summaries.")


if __name__ == "__main__":
    main()
