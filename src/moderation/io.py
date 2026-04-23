from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

_COURSE_TOTAL = re.compile(r"course\s*total", re.IGNORECASE)


def read_moodle_csv(
    path: str | Path,
    *,
    column: Optional[str] = None,
) -> tuple[pd.DataFrame, str]:
    """Read a Moodle gradebook CSV.

    Returns (dataframe, mark_column_name).
    If ``column`` is given, use it verbatim. Otherwise auto-detect a column
    whose header matches /course\\s*total/i. Missing marks ("-", blanks) become NaN.
    """
    path = Path(path)
    # na_values covers Moodle's "-" placeholder for ungraded items
    df = pd.read_csv(path, na_values=["-", ""], keep_default_na=True)

    if column is None:
        matches = [c for c in df.columns if _COURSE_TOTAL.search(str(c))]
        if not matches:
            raise ValueError(
                f"No 'Course total' column found in {path}. "
                f"Columns are: {list(df.columns)}. "
                f"Pass column= to specify explicitly."
            )
        column = matches[0]
    elif column not in df.columns:
        raise ValueError(
            f"Column {column!r} not found in {path}. "
            f"Columns are: {list(df.columns)}."
        )

    df[column] = pd.to_numeric(df[column], errors="coerce")
    return df, column


def write_moderated_csv(
    df: pd.DataFrame,
    column: str,  # noqa: ARG001 — kept in the signature for clarity at call sites
    moderated: np.ndarray,
    out: str | Path,
) -> None:
    """Write ``df`` with an appended ``Moderated`` column to ``out``."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = df.copy()
    result["Moderated"] = moderated
    result.to_csv(out, index=False)
