"""Load licensed HDB snapshots and create an in-memory, minimized projection."""

from __future__ import annotations

import csv
import hashlib
import hmac
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np

SOURCE_COLUMNS = (
    "month",
    "town",
    "flat_type",
    "block",
    "street_name",
    "storey_range",
    "floor_area_sqm",
    "flat_model",
    "lease_commence_date",
    "remaining_lease",
    "resale_price",
)
LEASE_RE = re.compile(r"^\s*(\d+)\s+years?(?:\s+(\d+)\s+months?)?\s*$", re.IGNORECASE)
STOREY_RE = re.compile(r"^\s*(\d+)\s+TO\s+(\d+)\s*$", re.IGNORECASE)
IDENTITY_KEY = hashlib.sha256(b"hdb-tabpfn-v2-2026-multimonth-v1 identity tokens").digest()


@dataclass(frozen=True)
class _Row:
    values: tuple[str, ...]
    ordinal: int
    year: int
    month: int
    town: str
    flat_type: str
    flat_model: str
    building_token: bytes
    storey_midpoint: float
    floor_area_sqm: float
    lease_commence_year: int
    remaining_lease_months: int
    building_age_months: int
    months_since_2017: int
    resale_price_sgd: float
    row_token: bytes


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _token(key: bytes, domain: bytes, value: str) -> bytes:
    return hmac.new(key, domain + b"\0" + value.encode("utf-8"), hashlib.sha256).digest()[:16]


def _lease_months(value: str) -> int:
    match = LEASE_RE.fullmatch(value)
    if not match:
        raise ValueError("invalid remaining-lease field")
    years, months = int(match.group(1)), int(match.group(2) or 0)
    if months >= 12:
        raise ValueError("remaining-lease months must be below 12")
    return years * 12 + months


def _storey_midpoint(value: str) -> float:
    match = STOREY_RE.fullmatch(value)
    if not match:
        raise ValueError("invalid storey-range field")
    low, high = int(match.group(1)), int(match.group(2))
    if low <= 0 or high < low:
        raise ValueError("invalid storey-range bounds")
    return (low + high) / 2.0


def _parse_month(value: str) -> tuple[int, int]:
    try:
        parsed = datetime.strptime(value, "%Y-%m")
    except ValueError as exc:
        raise ValueError("HDB month must use YYYY-MM format") from exc
    return parsed.year, parsed.month


def _read_rows(
    path: str | Path,
    *,
    role: Literal["training", "query"],
    evaluation_period: str,
    key: bytes,
) -> list[_Row]:
    selected: list[_Row] = []
    period_bounds: tuple[tuple[int, int], tuple[int, int]] | None = None
    if role == "query":
        try:
            period_start, period_end = evaluation_period.split(":", maxsplit=1)
        except ValueError as exc:
            raise ValueError("evaluation period must use YYYY-MM:YYYY-MM format") from exc
        period_bounds = (_parse_month(period_start), _parse_month(period_end))
        if period_bounds[0] > period_bounds[1]:
            raise ValueError("evaluation period start must not follow its end")
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != SOURCE_COLUMNS:
            raise ValueError("HDB CSV columns/order differ from the frozen source schema")
        for ordinal, record in enumerate(reader):
            values = tuple(str(record[name] or "").strip() for name in SOURCE_COLUMNS)
            year, month = _parse_month(values[0])
            if role == "training":
                if not 2017 <= year <= 2025:
                    continue
            else:
                assert period_bounds is not None
                if not (period_bounds[0] <= (year, month) <= period_bounds[1]):
                    continue
            if not all(values[index] for index in (1, 2, 3, 4, 5, 7, 8, 9, 10)):
                raise ValueError(f"incomplete eligible row at source line {ordinal + 2}")
            try:
                area = float(values[6])
                lease_start = int(values[8])
                remaining = _lease_months(values[9])
                price = float(values[10])
                storey = _storey_midpoint(values[5])
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"invalid eligible row at source line {ordinal + 2}") from exc
            if not all(math.isfinite(value) for value in (area, price, storey)):
                raise ValueError(f"non-finite eligible row at source line {ordinal + 2}")
            if area <= 0 or price <= 0 or lease_start > year or remaining < 0:
                raise ValueError(f"ineligible source row at line {ordinal + 2}")
            building_identity = values[3] + "\x1f" + values[4]
            # Context sampling must not depend on the target resale price.
            row_identity = "\x1f".join(values[:-1])
            selected.append(
                _Row(
                    values=values,
                    ordinal=ordinal,
                    year=year,
                    month=month,
                    town=values[1],
                    flat_type=values[2],
                    flat_model=values[7],
                    building_token=_token(key, b"hdb-building", building_identity),
                    storey_midpoint=storey,
                    floor_area_sqm=area,
                    lease_commence_year=lease_start,
                    remaining_lease_months=remaining,
                    building_age_months=year * 12 + month - lease_start * 12 - 1,
                    months_since_2017=(year - 2017) * 12 + month - 1,
                    resale_price_sgd=price,
                    row_token=_token(key, b"hdb-row", row_identity),
                )
            )
    return selected


def load_training_and_query(
    training_snapshot: str | Path,
    evaluation_snapshot: str | Path,
    *,
    evaluation_period: str,
) -> tuple[dict[str, np.ndarray], dict[str, list[str]], dict[str, str]]:
    """Load a new, single HDB snapshot into training and query roles.

    The same source snapshot supplies the frozen 2017–2025 model-training pool
    and a contiguous later evaluation period. The 2026 evaluation rows may
    contribute strictly prior labels to features for later evaluation months,
    while contexts and fitted models remain restricted to 2017–2025.
    This deliberately does not open or reuse the earlier local research CSV.
    """
    try:
        period_start, period_end = evaluation_period.split(":", maxsplit=1)
    except ValueError as exc:
        raise ValueError("evaluation period must use YYYY-MM:YYYY-MM format") from exc
    start = _parse_month(period_start)
    end = _parse_month(period_end)
    if start != (2026, 1) or end != (2026, 10):
        raise ValueError("this protocol evaluates January through October 2026 only")
    if start > end:
        raise ValueError("evaluation period start must not follow its end")
    key = IDENTITY_KEY
    training_hash = sha256_file(training_snapshot)
    evaluation_hash = sha256_file(evaluation_snapshot)
    if training_hash != evaluation_hash:
        raise ValueError("training and query roles must come from one identical snapshot")
    train_rows = _read_rows(
        training_snapshot,
        role="training",
        evaluation_period=evaluation_period,
        key=key,
    )
    query_rows = _read_rows(
        evaluation_snapshot,
        role="query",
        evaluation_period=evaluation_period,
        key=key,
    )
    if not train_rows or not query_rows:
        raise ValueError("the frozen training pool or requested evaluation period is empty")
    query_month_counts = {
        f"{year:04d}-{month:02d}": sum(
            row.year == year and row.month == month for row in query_rows
        )
        for year, month in sorted({(row.year, row.month) for row in query_rows})
    }
    expected_months = [f"2026-{month:02d}" for month in range(1, 11)]
    if list(query_month_counts) != expected_months:
        raise ValueError("the fresh source snapshot must contain every month from 2026-01 to 2026-10")
    train_types = {row.flat_type for row in train_rows}
    unknown_test_types = sorted({row.flat_type for row in query_rows}.difference(train_types))
    if unknown_test_types:
        raise ValueError("evaluation period contains a flat type without a frozen specialist")

    town_vocab = sorted({row.town for row in train_rows})
    type_vocab = sorted(train_types)
    model_vocab = sorted({row.flat_model for row in train_rows})
    town_map = {value: index for index, value in enumerate(town_vocab)}
    type_map = {value: index for index, value in enumerate(type_vocab)}
    model_map = {value: index for index, value in enumerate(model_vocab)}
    rows = train_rows + query_rows
    arrays = {
        "town": np.asarray([town_map.get(row.town, -1) for row in rows], dtype=np.int16),
        "flat_type": np.asarray([type_map.get(row.flat_type, -1) for row in rows], dtype=np.int16),
        "building_token": np.asarray([row.building_token for row in rows], dtype="|S16"),
        "storey_midpoint": np.asarray([row.storey_midpoint for row in rows], dtype=np.float32),
        "floor_area_sqm": np.asarray([row.floor_area_sqm for row in rows], dtype=np.float32),
        "flat_model": np.asarray([model_map.get(row.flat_model, -1) for row in rows], dtype=np.int16),
        "lease_commence_year": np.asarray([row.lease_commence_year for row in rows], dtype=np.int16),
        "remaining_lease_months": np.asarray([row.remaining_lease_months for row in rows], dtype=np.int16),
        "building_age_months": np.asarray([row.building_age_months for row in rows], dtype=np.int16),
        "registration_year": np.asarray([row.year for row in rows], dtype=np.int16),
        "registration_month": np.asarray([row.month for row in rows], dtype=np.int8),
        "months_since_2017": np.asarray([row.months_since_2017 for row in rows], dtype=np.int16),
        "resale_price_sgd": np.asarray([row.resale_price_sgd for row in rows], dtype=np.float64),
        "row_token": np.asarray(
            [row.row_token.hex().encode("ascii") for row in rows], dtype="|S32"
        ),
        "role": np.asarray([0] * len(train_rows) + [2] * len(query_rows), dtype=np.int8),
    }
    metadata = {
        "town_vocabulary": town_vocab,
        "flat_type_vocabulary": type_vocab,
        "flat_model_vocabulary": model_vocab,
        "training_rows": len(train_rows),
        "query_rows": len(query_rows),
        "evaluation_period": evaluation_period,
        "query_rows_by_month": query_month_counts,
    }
    hashes = {
        "source_snapshot_sha256": training_hash,
    }
    return arrays, metadata, hashes
