from datetime import date

import polars as pl
import pytest

from finlogic_data.validation import validate

TODAY = date(2026, 12, 27)


@pytest.fixture
def accounts() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "cvm_id": [1, 1],
            "is_consolidated": [True, True],
            "period_end": [date(2026, 9, 30)] * 2,
            "code": ["1", "2"],
            "account_pt": ["Ativo Total", "Passivo Total"],
            "value": [1e6, 1e6],
        }
    )


@pytest.fixture
def companies() -> pl.DataFrame:
    ids = list(range(1, 252))
    return pl.DataFrame(
        {
            "cvm_id": ids,
            "ticker": [f"T{i}" for i in ids],
            "price_date": [date(2026, 12, 23)] * len(ids),
        }
    )


def test_good_data_has_no_problems(accounts, companies):
    assert validate(accounts, companies, accounts, TODAY) == []


def test_problems_are_reported(accounts, companies):
    unbalanced = accounts.with_columns(value=pl.Series([1e6, 5e6]))
    assert validate(unbalanced, companies, None, TODAY) == [
        "assets and liabilities don't match"
    ]
    shrunk = validate(accounts, companies, pl.concat([accounts] * 2), TODAY)
    assert shrunk == ["fewer accounts than in the last release"]
    old = validate(accounts, companies, None, date(2027, 12, 1))
    assert old == ["outdated prices", "outdated statements"]
    untraded = companies.with_columns(ticker=pl.lit(None, pl.String))
    assert validate(accounts, untraded, None, TODAY) == ["too few traded companies"]
