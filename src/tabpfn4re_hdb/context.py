"""Frozen target-blind context selection for flat-type specialists."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any

import numpy as np


CONTEXT_DOMAIN = b"hdb-flat-type-context-v2-2026-multimonth-v1"


def flat_type_contexts(
    arrays: dict[str, np.ndarray], *, rows_per_type: int = 2_000
) -> dict[int, np.ndarray]:
    """Select a balanced context from role-0 rows, matching the frozen policy."""
    if rows_per_type < 1:
        raise ValueError("rows_per_type must be positive")
    required = {"role", "flat_type", "town", "registration_year", "row_token"}
    missing = sorted(required.difference(arrays))
    if missing:
        raise ValueError(f"context inputs missing fields: {missing}")
    train = np.flatnonzero(np.asarray(arrays["role"]) == 0)
    result: dict[int, np.ndarray] = {}
    for flat_type in sorted(set(np.asarray(arrays["flat_type"])[train].astype(int).tolist())):
        candidates = train[np.asarray(arrays["flat_type"])[train] == flat_type]
        groups: dict[tuple[int, int], dict[bytes, list[int]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for index in candidates:
            token = bytes(arrays["row_token"][index])
            if len(token) != 32:
                raise ValueError("row_token must be a 32-byte hexadecimal identifier")
            group = (
                int(arrays["town"][index]),
                int(arrays["registration_year"][index]),
            )
            groups[group][token].append(int(index))
        ordered_groups = {
            key: sorted(
                (
                    hashlib.sha256(CONTEXT_DOMAIN + token).digest(),
                    token,
                    indices,
                )
                for token, indices in values.items()
            )
            for key, values in groups.items()
        }
        selected: list[int] = []
        cursors = {key: 0 for key in ordered_groups}
        while len(selected) < rows_per_type:
            advanced = False
            for group in sorted(ordered_groups):
                cursor = cursors[group]
                if cursor >= len(ordered_groups[group]):
                    continue
                _, _, indices = ordered_groups[group][cursor]
                cursors[group] += 1
                advanced = True
                # Rows with identical non-target fields stay together, so a
                # price-dependent tie-break cannot determine which duplicate
                # outcomes enter the context.
                if len(selected) + len(indices) <= rows_per_type:
                    selected.extend(indices)
                    if len(selected) == rows_per_type:
                        break
            if not advanced:
                break
        result[flat_type] = np.asarray(selected, dtype=np.int64)
    return result
