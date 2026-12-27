"""Build `companies.parquet` from CVM registrations and B3 trading data."""

import base64
import io
import json
import zipfile
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import requests

PRICES_URL = "https://bvmf.bmfbovespa.com.br/InstDados/SerHist/COTAHIST_D{:%d%m%Y}.ZIP"
LISTED_URL = "https://sistemaswebb3-listados.b3.com.br/listedCompaniesProxy/CompanyCall/GetInitialCompanies/"
# Liquidity is an average, so that a slow session doesn't change who is liquid
SESSIONS = 20
MAX_DAYS_BACK = 45
FRIDAY = 5
TIMEOUT = (10, 60)


def build_companies(filings: list[Path]) -> pl.DataFrame:
    """One row per company. Market columns are null if it isn't traded."""
    registered = pl.concat([read_registrations(path) for path in filings])
    return (
        registered.sort("reference", "version")
        .unique("cvm_id", keep="last")
        .drop("reference", "version")
        .join(build_market(), on="cvm_id", how="left")
        .sort("volume", descending=True, nulls_last=True)
        .select(
            "cvm_id",
            "ticker",
            "name",
            "segment",
            "cnpj",
            "tickers",
            "price",
            "volume",
            "price_date",
            "in_restructuring",
        )
    )


def read_registrations(path: Path) -> pl.DataFrame:
    """Read the names and IDs in the index of a CVM zip file."""
    with zipfile.ZipFile(path) as archive:
        content = archive.read(f"{path.stem}.csv")
    df = pl.read_csv(
        io.BytesIO(content),
        separator=";",
        encoding="iso-8859-1",
        quote_char=None,
        infer_schema=False,
    )
    return df.select(
        cvm_id=pl.col("CD_CVM").cast(pl.UInt32),
        name=pl.col("DENOM_CIA")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
        .str.replace(r"^BCO ", "BANCO "),
        cnpj="CNPJ_CIA",
        reference=pl.col("DT_REFER").str.to_date(),
        version=pl.col("VERSAO").cast(pl.Int32),
    )


def build_market() -> pl.DataFrame:
    """Summarize the last sessions by listed company."""
    prices = pl.concat(list(iter_last_sessions()))
    n_sessions = prices["date"].n_unique()
    return (
        prices.sort("date")
        .group_by("ticker")
        .agg(
            pl.col("price", "date", "in_restructuring").last(),
            volume=pl.col("volume").sum() / n_sessions,
        )
        .with_columns(issuer=pl.col("ticker").str.slice(0, 4))
        .join(fetch_listed_companies(), on="issuer")
        .sort("volume", descending=True)
        .group_by("cvm_id", maintain_order=True)
        .agg(
            pl.col("ticker", "price", "in_restructuring", "segment").first(),
            price_date=pl.col("date").first(),
            tickers="ticker",
            volume=pl.col("volume").sum().round(2),
        )
    )


def iter_last_sessions() -> Iterator[pl.DataFrame]:
    found = 0
    for days_ago in range(1, MAX_DAYS_BACK + 1):
        day = date.today() - timedelta(days=days_ago)
        if day.isoweekday() > FRIDAY:
            continue
        response = requests.get(PRICES_URL.format(day), timeout=TIMEOUT)
        if response.status_code == requests.codes.not_found:
            continue
        response.raise_for_status()
        yield parse_prices(response.content)
        found += 1
        if found == SESSIONS:
            return
    raise RuntimeError(f"Only {found} B3 sessions in the last {MAX_DAYS_BACK} days")


def parse_prices(content: bytes) -> pl.DataFrame:
    """Parse the fixed-width file described in B3's SeriesHistoricas_Layout.pdf."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        lines = archive.read(archive.namelist()[0]).decode("iso-8859-1").splitlines()

    def field(start: int, length: int) -> pl.Expr:
        return pl.col("line").str.slice(start, length).str.strip_chars()

    bdi_code = field(10, 2)
    return (
        pl.DataFrame({"line": lines})
        # Quotes, in the cash market, of regular lots or companies in restructuring
        .filter(
            field(0, 2) == "01",
            field(24, 3) == "010",
            bdi_code.is_in(["02", "07", "08"]),
        )
        .select(
            ticker=field(12, 12),
            date=field(2, 8).str.to_date("%Y%m%d"),
            price=field(108, 13).cast(pl.Float64)
            / 100
            / field(210, 7).cast(pl.Float64),
            volume=field(170, 18).cast(pl.Float64) / 100,
            in_restructuring=bdi_code != "02",
        )
    )


def fetch_listed_companies() -> pl.DataFrame:
    """Return the companies listed on B3 by the prefix of their tickers."""
    rows, page, total_pages = [], 1, 1
    while page <= total_pages:
        query = json.dumps({"language": "pt-br", "pageNumber": page, "pageSize": 120})
        url = LISTED_URL + base64.b64encode(query.encode()).decode()
        response = requests.get(url, timeout=TIMEOUT)
        response.raise_for_status()
        data = response.json()
        rows += data["results"]
        total_pages = data["page"]["totalPages"]
        page += 1
    return (
        pl.DataFrame(rows, infer_schema_length=None)
        .filter(pl.col("type").cast(pl.String) == "1", pl.col("codeCVM") != "0")
        .select(
            issuer="issuingCompany",
            cvm_id=pl.col("codeCVM").cast(pl.UInt32),
            segment=pl.col("segmentEng")
            .str.strip_chars()
            .str.to_lowercase()
            .str.replace_all(". ", ", ", literal=True)
            .replace("em branco", None),
        )
        .unique("issuer")
    )
