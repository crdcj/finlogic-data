from typing import Any

import polars as pl

from src.config import FINANCIALS_PARQUET, PROCESSED_DIR, ensure_directories

ensure_directories()
PROCESSED_GLOB_DFP = str(PROCESSED_DIR / "dfp*.parquet")
PROCESSED_GLOB_ITR = str(PROCESSED_DIR / "itr*.parquet")

sort_format = {
    "cvm_id": False,
    "is_annual": False,
    "is_consolidated": False,
    "acc_code": False,
    "period_reference": True,
    "period_begin": False,
    "period_end": False,
}
SORT_COLS = list(sort_format.keys())
DESC_ORDER = list(sort_format.values())
# There is a partial quarter and a full quarter after first quarter reports
# Keep only the full quarter. Also keeps only LTM instead of a partial quarter
# if both are available.
DUPL_COLS = ["cvm_id", "is_annual", "is_consolidated", "acc_code", "period_end"]
# Income (3) and cash flow (6) statements are accumulated over a period.
IS_FLOW = pl.col("acc_code").cast(pl.String).str.contains("^[36]")


def sort_reports(df: pl.LazyFrame) -> pl.LazyFrame:
    """Put the preferred row of each DUPL_COLS group first.

    The newest report comes first, even if it restates the value to zero. When a
    single report repeats an account, values other than zero are preferred.
    """
    return df.sort(
        [*SORT_COLS, pl.col("acc_value") == 0],
        descending=[*DESC_ORDER, False],
        maintain_order=True,
    )


def one_year_before(date: pl.Expr) -> pl.Expr:
    """Same date in the previous year, keeping month ends (Feb 28 -> Feb 29)."""
    previous = date.dt.offset_by("-1y")
    return (
        pl.when(date == date.dt.month_end())
        .then(previous.dt.month_end())
        .otherwise(previous)
    )


def read_dfp() -> pl.DataFrame:
    q = (
        pl.scan_parquet(PROCESSED_GLOB_DFP)
        .pipe(sort_reports)
        .unique(subset=DUPL_COLS, keep="first", maintain_order=True)
        .with_columns(pl.col("period_end").max().over("cvm_id").alias("last_annual"))
    )
    return q.collect()


def get_itr_dict() -> dict[Any, Any]:
    q = (
        pl.scan_parquet(PROCESSED_GLOB_ITR)
        .select("cvm_id", "period_end")
        .unique()
        .sort("cvm_id", "period_end")
        .group_by("cvm_id")
        .agg(pl.col("period_end").tail(5))
        .with_columns(
            (pl.col("period_end").list.gather([0, -1])).alias("target_quarters")
        )
        .select("cvm_id", "target_quarters")
    )
    periods_to_read = q.collect()
    d = periods_to_read.to_dict(as_series=False)
    d = {
        cvm_id: target_quarters
        for cvm_id, target_quarters in zip(d["cvm_id"], d["target_quarters"])
    }
    return d


def read_itr() -> pl.DataFrame:
    d = get_itr_dict()
    q = (
        pl.scan_parquet(PROCESSED_GLOB_ITR)
        .filter(
            (
                pl.col("period_end")
                == (pl.col("cvm_id").replace_strict(d, default=[])).list.first()
            )
            | (
                pl.col("period_end")
                == (pl.col("cvm_id").replace_strict(d, default=[])).list.last()
            )
        )
        .with_columns(pl.col("period_end").max().over("cvm_id").alias("last_quarter"))
        .pipe(sort_reports)
        .unique(subset=DUPL_COLS, keep="first", maintain_order=True)
    )
    return q.collect()


def add_account_keys(df: pl.DataFrame) -> pl.DataFrame:
    """Add the columns used to recognize the same account in different reports.

    The code alone is not enough. Companies reuse the codes of their own accounts
    and some of them, mostly banks, use one chart of accounts in the quarterly
    reports and another one in the annual report. "acc_id" is the normalized
    account name and "acc_parent" is the parent code, where the account is searched
    for when its code changes.
    """
    code = pl.col("acc_code").cast(pl.String)
    name = (
        pl.col("acc_name")
        .cast(pl.String)
        .str.normalize("NFKD")
        .str.replace_all(r"\p{M}", "")
        .str.to_lowercase()
        .str.replace_all(r"[^a-z0-9]+", " ")
        # Ignore wording changes, e.g. "Receitas da" and "Receitas de"
        .str.replace_all(r"\b(a|as|o|os|e|ou|d[aeo]s?|n[ao]s?|pel[ao]s?)\b", "")
        .str.replace_all(r"\blucro +prejuizo\b", "resultado")
        .str.replace_all(r"\bliquido\b", "")
        .str.replace_all(" ", "")
    )
    return df.with_columns(
        code.str.head(1).alias("statement"),
        name.alias("acc_id"),
        code.str.replace(r"\.[^.]*$", "").alias("acc_parent"),
    )


def add_matching_value(df: pl.DataFrame, other: pl.DataFrame, name: str):
    """Add to df the value that each of its accounts has in another report.

    The value is null when the account isn't found with the same name, either in
    the same code or, if there is no ambiguity, under the same parent account.
    """
    same_code = ["cvm_id", "is_consolidated", "acc_code", "acc_id"]
    same_parent = ["cvm_id", "is_consolidated", "acc_parent", "acc_id"]
    by_code = other.select(*same_code, pl.col("acc_value").alias(name))
    by_parent = other.filter(pl.len().over(same_parent) == 1).select(
        *same_parent, pl.col("acc_value").alias("moved_value")
    )
    return (
        df.join(by_code, on=same_code, how="left")
        .join(by_parent, on=same_parent, how="left")
        .with_columns(
            pl.when(pl.len().over(same_parent) == 1)
            .then(pl.coalesce(name, "moved_value"))
            .otherwise(name)
            .alias(name)
        )
        .drop("moved_value")
    )


def build_ltm_df(df: pl.DataFrame) -> pl.DataFrame:
    """Adjust income and cash flow statements to LTM (Last Twelve Months).
    To get the LTM values, we need to sum the current accumulated quarter with
    the difference between the last annual value and the previous accumulated
    quarter. Provided that quarterly values are always accumulated, we can use
    the following formula:
    LTM = current quarter + (last annual - previous quarter)
    Example for 1Q23: LTM = 1Q23 + (A22 - 1Q22)
    Example for 3Q23: LTM = 3Q23 + (A22 - 3Q22)

    Returns all the income and cash flow rows of the last quarter. The ones that
    can't be adjusted keep the accumulated value and have "is_ltm" set to False.
    """
    flows = (
        df.filter(IS_FLOW, pl.col("last_quarter") > pl.col("last_annual"))
        .with_columns(one_year_before(pl.col("last_quarter")).alias("previous_quarter"))
        .pipe(add_account_keys)
    )
    annual = flows.filter("is_annual", pl.col("period_end") == pl.col("last_annual"))
    quarters = flows.filter(~pl.col("is_annual"))
    quarter = quarters.filter(pl.col("period_end") == pl.col("last_quarter"))
    previous = quarters.filter(pl.col("period_end") == pl.col("previous_quarter"))

    # The formula only works if the three statements exist and fit together.
    statement = ["cvm_id", "is_consolidated", "statement"]
    begin = pl.col("period_begin").min()
    # There is no previous quarter to subtract if the company is that new.
    is_new_company = pl.col("previous_begin").is_null() & (
        pl.col("annual_begin") > pl.col("previous_quarter")
    )
    is_valid_statement = (
        (pl.col("last_annual") > pl.col("previous_quarter"))
        & (pl.col("quarter_begin") == pl.col("last_annual").dt.offset_by("1d"))
        & ((pl.col("annual_begin") == pl.col("previous_begin")) | is_new_company)
    ).fill_null(False)

    value_annual = pl.col("acc_value_annual")
    value_previous = pl.col("acc_value_previous")
    # An account missing in just one of the reports, while the other one has a
    # value, was probably renamed. It is not safe to assume it is zero.
    is_missing_annual = value_annual.is_null() & (value_previous.fill_null(0) != 0)
    is_missing_previous = (
        value_previous.is_null()
        & (value_annual.fill_null(0) != 0)
        & ~is_new_company.fill_null(False)
    )
    ltm_value = (
        pl.col("acc_value") + value_annual.fill_null(0) - value_previous.fill_null(0)
    )

    return (
        quarter.with_columns(begin.over(statement).alias("quarter_begin"))
        .join(
            annual.group_by(statement).agg(begin.alias("annual_begin")),
            on=statement,
            how="left",
        )
        .join(
            previous.group_by(statement).agg(begin.alias("previous_begin")),
            on=statement,
            how="left",
        )
        .pipe(add_matching_value, annual, "acc_value_annual")
        .pipe(add_matching_value, previous, "acc_value_previous")
        .with_columns(
            (is_valid_statement & ~is_missing_annual & ~is_missing_previous).alias(
                "is_ltm"
            )
        )
        .with_columns(
            pl.when("is_ltm")
            .then(ltm_value.round(2))
            .otherwise("acc_value")
            .alias("acc_value"),
            # Adjust period_begin to match period_end
            pl.when("is_ltm")
            .then("previous_quarter")
            .otherwise("period_begin")
            .alias("period_begin"),
        )
        # Zeros are only useful here to show that the LTM value is unknown.
        .filter(
            (pl.col("acc_value") != 0)
            | (~pl.col("is_ltm") & ((value_annual != 0) | (value_previous != 0)))
        )
        .select(*df.columns, "is_ltm")
    )


def build_financials_df():
    itr = read_itr()
    dfp = read_dfp()
    df = (
        pl.concat([itr, dfp], how="diagonal")
        .with_columns(
            pl.col("last_annual").max().over("cvm_id").alias("last_annual"),
            pl.col("last_quarter").max().over("cvm_id").alias("last_quarter"),
        )
        .filter(pl.col("last_annual").is_not_null())
        .filter(
            pl.col("is_annual")
            | (~pl.col("is_annual") & (pl.col("last_quarter") > pl.col("last_annual")))
        )
    )
    ltm = build_ltm_df(df)
    is_replaced_by_ltm = (
        IS_FLOW
        & ~pl.col("is_annual")
        & (pl.col("period_end") == pl.col("last_quarter"))
    )
    # "is_ltm" only applies to quarterly income and cash flow statements.
    others = df.filter(~is_replaced_by_ltm, pl.col("acc_value") != 0).with_columns(
        pl.when(IS_FLOW & ~pl.col("is_annual")).then(False).alias("is_ltm")
    )
    return pl.concat([others, ltm]).lazy().pipe(sort_reports).collect()


def run():
    df = build_financials_df()
    df.write_parquet(FINANCIALS_PARQUET, compression="zstd")
