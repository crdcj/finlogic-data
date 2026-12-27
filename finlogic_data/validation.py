"""Checks that must pass before the datasets are published."""

from datetime import date, timedelta

import polars as pl

MAX_LOSS = 0.01
MAX_BALANCE_GAP = 2_000  # Statements are rounded to thousands
MIN_TRADED = 200


def validate(
    accounts: pl.DataFrame,
    companies: pl.DataFrame,
    previous_accounts: pl.DataFrame | None = None,
    today: date | None = None,
) -> list[str]:
    """Return the problems found. An empty list means that it's safe to publish."""
    today = today or date.today()
    keys = ["cvm_id", "is_consolidated", "period_end"]
    totals = (
        accounts.filter(pl.col("code").is_in(["1", "2"]))
        .group_by(keys)
        .agg(gap=pl.col("value").max() - pl.col("value").min())
    )
    last_session = companies["price_date"].max()
    last_period = accounts["period_end"].max()
    checks = {
        "accounts with repeated keys": not accounts.select(*keys, "code", "account_pt")
        .is_duplicated()
        .any(),
        "repeated companies": companies["cvm_id"].is_unique().all(),
        "assets and liabilities don't match": totals.select(
            (pl.col("gap") <= MAX_BALANCE_GAP).mean()
        ).item()
        > 1 - MAX_LOSS,
        "accounts of unknown companies": accounts["cvm_id"]
        .unique()
        .is_in(companies["cvm_id"].implode())
        .all(),
        "outdated prices": isinstance(last_session, date)
        and last_session >= today - timedelta(days=10),
        "outdated statements": isinstance(last_period, date)
        and last_period >= today - timedelta(days=200),
        "too few traded companies": companies["ticker"].count() > MIN_TRADED,
    }
    if previous_accounts is not None:
        checks["fewer accounts than in the last release"] = (
            accounts.height >= previous_accounts.height * (1 - MAX_LOSS)
        )
    return [problem for problem, passed in checks.items() if not passed]
