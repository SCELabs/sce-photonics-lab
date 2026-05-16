from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable


def write_csv_rows(
    output_path: Path,
    rows: Iterable[dict[str, object]],
    fieldnames: list[str] | None = None,
) -> int:
    rows_list = list(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows_list:
        if fieldnames is None:
            raise ValueError("fieldnames are required when writing an empty row set.")
    else:
        if fieldnames is None:
            fieldnames = list(rows_list[0].keys())

    assert fieldnames is not None
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_list)
    return len(rows_list)


def parse_float_csv(values: str) -> list[float]:
    return [float(item.strip()) for item in values.split(",") if item.strip()]


def parse_int_csv(values: str) -> list[int]:
    return [int(item.strip()) for item in values.split(",") if item.strip()]
