"""Evaluation protocol: forecast origins and the Test-set gate.

Test (d_1914..d_1941) is the final holdout. Any code path that reads Test-period actuals for
scoring, plotting or selection must go through `horizon_actuals` / `require_final_test_eval`,
which refuse unless the caller passes `final_test_eval=True` explicitly. The default for every
development workflow is `FINAL_TEST_EVAL = False`.
"""

from __future__ import annotations

import pandas as pd

from src.features.build_features import (
    HORIZON_DAYS,
    TEST_MAX_D_NUM,
    TEST_MIN_D_NUM,
    TRAIN_MAX_D_NUM,
    VALID_MAX_D_NUM,
)

FINAL_TEST_EVAL: bool = False

VALID_ORIGIN_D: int = TRAIN_MAX_D_NUM  # 1885 -> horizon d_1886..d_1913
TEST_ORIGIN_D: int = VALID_MAX_D_NUM  # 1913 -> horizon d_1914..d_1941
# Earlier backtest origin whose horizon d_1858..d_1885 contains Easter 2016 (2016-03-27 = d_1885).
EVENT_BACKTEST_ORIGIN_D: int = 1857


class TestSetLockedError(PermissionError):
    """Raised when Test-period actuals are requested without final_test_eval=True."""


def require_final_test_eval(final_test_eval: bool, what: str) -> None:
    if final_test_eval is not True:
        raise TestSetLockedError(
            f"{what} touches the Test period d_{TEST_MIN_D_NUM}..d_{TEST_MAX_D_NUM}. "
            "It is locked during development; pass final_test_eval=True only for the one-time final evaluation."
        )


def horizon_days(origin_d: int, horizon: int = HORIZON_DAYS) -> range:
    return range(origin_d + 1, origin_d + horizon + 1)


def horizon_actuals(
    sales_clean: pd.DataFrame,
    origin_d: int,
    *,
    horizon: int = HORIZON_DAYS,
    final_test_eval: bool = FINAL_TEST_EVAL,
) -> pd.DataFrame:
    """Return the complete actuals grid [id, d_num, sales] for days origin+1..origin+horizon.

    Raises TestSetLockedError if any requested day lies in the Test period and
    final_test_eval is not True.
    """
    last = origin_d + horizon
    if last >= TEST_MIN_D_NUM:
        require_final_test_eval(final_test_eval, f"actuals for d_{origin_d + 1}..d_{last}")
    if last > TEST_MAX_D_NUM:
        raise ValueError(f"horizon ends at d_{last}, beyond the last available day d_{TEST_MAX_D_NUM}")
    rows = sales_clean.loc[sales_clean["d_num"].between(origin_d + 1, last), ["id", "d_num", "sales"]]
    out = pd.DataFrame(
        {"id": rows["id"].astype(str).to_numpy(), "d_num": rows["d_num"].astype("int64").to_numpy(), "sales": rows["sales"].astype("float64").to_numpy()}
    )
    return out.sort_values(["id", "d_num"]).reset_index(drop=True)
