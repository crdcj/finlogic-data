from datetime import date

import polars as pl
import pytest

from finlogic_data.statements import build_accounts

Q3, LAST_Q3 = date(2026, 9, 30), date(2025, 9, 30)
FY, LAST_FY = date(2025, 12, 31), date(2024, 12, 31)


def filing(
    reference: date, end: date, *accounts: tuple[str, str, float]
) -> pl.DataFrame:
    """Create the income statement of a period, accumulated since January."""
    return pl.DataFrame(
        [
            (
                1,
                True,
                code[0],
                reference,
                date(end.year, 1, 1),
                end,
                code,
                name,
                True,
                value,
            )
            for code, name, value in accounts
        ],
        schema={
            "cvm_id": pl.UInt32,
            "is_consolidated": pl.Boolean,
            "statement": pl.String,
            "reference": pl.Date,
            "begin": pl.Date,
            "end": pl.Date,
            "code": pl.String,
            "name": pl.String,
            "is_fixed": pl.Boolean,
            "value": pl.Float64,
        },
        orient="row",
    )


def build(annual: list[pl.DataFrame], quarterly: list[pl.DataFrame]) -> dict:
    accounts = build_accounts(pl.concat(annual), pl.concat(quarterly))
    rows = accounts.select("period_end", "code", "value").rows()
    return {(end, code): value for end, code, value in rows}


def test_quarters_cover_twelve_months():
    values = build(
        [filing(FY, FY, ("3.01", "Receita", 100.0))],
        [
            filing(Q3, Q3, ("3.01", "Receita", 90.0)),
            filing(Q3, LAST_Q3, ("3.01", "Receita", 70.0)),
        ],
    )
    assert values == {(FY, "3.01"): 100.0, (Q3, "3.01"): 90.0 + 100.0 - 70.0}


def test_zero_is_a_value_in_the_last_twelve_months():
    values = build(
        [filing(FY, FY, ("3.01", "Receita", 100.0), ("3.02", "Custo", -30.0))],
        [
            filing(Q3, Q3, ("3.01", "Receita", 90.0), ("3.02", "Custo", 0.0)),
            filing(Q3, LAST_Q3, ("3.01", "Receita", 70.0), ("3.02", "Custo", -10.0)),
        ],
    )
    assert values[Q3, "3.02"] == pytest.approx(-20.0)


def test_partial_year_is_left_out_without_the_annual_filing():
    """TIM has no consolidated annual statements for 2025, only empty ones."""
    values = build(
        [filing(FY, FY, ("3.01", "Receita", 0.0))],
        [
            filing(Q3, Q3, ("3.01", "Receita", 90.0)),
            filing(Q3, LAST_Q3, ("3.01", "Receita", 70.0)),
        ],
    )
    assert values == {}


def test_accounts_are_matched_by_name_not_by_code():
    values = build(
        [
            filing(
                FY,
                FY,
                ("6.01.01.02", "Depreciação", 40.0),
                ("6.01.01.03", "Juros", 5.0),
            )
        ],
        [
            filing(Q3, Q3, ("6.01.01.03", "Depreciação", 33.0)),
            filing(Q3, LAST_Q3, ("6.01.01.03", "Depreciação", 30.0)),
        ],
    )
    assert values[Q3, "6.01.01.03"] == pytest.approx(33.0 + 40.0 - 30.0)


def test_restated_period_replaces_the_original():
    values = build(
        [
            filing(LAST_FY, LAST_FY, ("3.01", "Receita", 80.0)),
            filing(FY, LAST_FY, ("3.01", "Receita", 75.0)),
            filing(FY, FY, ("3.01", "Receita", 100.0)),
        ],
        [filing(Q3, Q3, ("3.01", "Receita", 1.0))],
    )
    assert values[LAST_FY, "3.01"] == pytest.approx(75.0)
