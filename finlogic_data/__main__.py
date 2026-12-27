"""Build and check the datasets: python -m finlogic_data FILINGS OUTPUT [PREVIOUS]."""

import sys
from datetime import date
from pathlib import Path

import polars as pl

from finlogic_data.companies import build_companies
from finlogic_data.statements import build_accounts, read_filings
from finlogic_data.validation import validate

FIRST_YEAR = 2010


def main(filings: str, output: str, previous: str | None = None) -> None:
    annual = sorted(Path(filings).glob("dfp_*.zip"))
    quarterly = sorted(Path(filings).glob("itr_*.zip"))
    # In January, there may be no filings of the current year yet
    expected = date.today().year - FIRST_YEAR
    if len(annual) < expected or len(quarterly) < expected - 1:
        sys.exit(f"Missing CVM files: {len(annual)} DFP and {len(quarterly)} ITR")

    accounts = build_accounts(
        pl.concat(map(read_filings, annual)), pl.concat(map(read_filings, quarterly))
    )
    companies = build_companies(annual + quarterly)

    last = Path(previous, "accounts.parquet") if previous else None
    last_accounts = pl.read_parquet(last) if last and last.exists() else None
    if problems := validate(accounts, companies, last_accounts):
        sys.exit("Not published: " + "; ".join(problems))

    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in {"accounts": accounts, "companies": companies}.items():
        # Small row groups let FinLogic read a single company without the others
        path = folder / f"{name}.parquet"
        df.write_parquet(path, compression_level=12, row_group_size=200_000)
    print(f"{accounts.height:,} accounts of {companies.height:,} companies")


if __name__ == "__main__":
    main(*sys.argv[1:])
