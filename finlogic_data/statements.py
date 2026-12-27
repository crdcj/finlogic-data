"""Build `accounts.parquet` from the original CVM filings.

Every flow (income, cash flow and value added statements) covers twelve months.
Annual figures come from the DFP filings. The other quarters come from the ITR
filings, whose flows are accumulated in the fiscal year, so they are converted:

    last twelve months = year to date + last annual - previous year to date
"""

import io
import zipfile
from pathlib import Path

import polars as pl

STATEMENTS = ("BPA", "BPP", "DRE", "DFC_MI", "DFC_MD", "DVA")
# Opening and closing cash balances aren't flows, so they can't be accumulated.
CASH_BALANCES = ("6.05.01", "6.05.02")

COMPANY = ["cvm_id", "is_consolidated"]
STATEMENT = [*COMPANY, "statement"]
ACCOUNT = [*STATEMENT, "code", "name"]

# There are two charts of accounts for banks, and some of them use one in the annual
# filings and the other in the quarterly ones.
SYNONYMS = {
    "Receitas de Intermediação Financeira": "Receitas da Intermediação Financeira",
    "Despesas de Intermediação Financeira": "Despesas da Intermediação Financeira",
    "Resultado Bruto de Intermediação Financeira": "Resultado Bruto Intermediação Financeira",
    "Outras Despesas e Receitas Operacionais": "Outras Despesas/Receitas Operacionais",
    "Resultado antes dos Tributos sobre o Lucro": "Resultado Antes dos Tributos sobre o Lucro",
    "Lucro ou Prejuízo das Operações Continuadas": "Resultado Líquido das Operações Continuadas",
    "Lucro ou Prejuízo Líquido do Período": "Lucro/Prejuízo do Período",
    "Lucro ou Prejuízo Líquido Consolidado do Período": "Lucro/Prejuízo Consolidado do Período",
    "Efeitos de Variação Cambial s/ Caixa e Equivalentes": "Variação Cambial s/ Caixa e Equivalentes",
}

TRANSLATIONS = Path(__file__).with_name("translations.parquet")


def read_filings(path: Path) -> pl.DataFrame:
    """Read every statement of a CVM zip file, keeping only the last versions."""
    with zipfile.ZipFile(path) as archive:
        frames = [
            _read_statement(archive.read(name))
            for name in archive.namelist()
            if any(f"_{statement}_" in name for statement in STATEMENTS)
        ]
    return (
        pl.concat(frames)
        .filter(
            pl.col("version") == pl.col("version").max().over("cvm_id", "reference")
        )
        # The year to date comes along with the isolated quarter. Keep the former.
        .filter(
            (
                pl.col("begin")
                == pl.col("begin").min().over(*STATEMENT, "reference", "end")
            )
            | pl.col("begin").is_null()
        )
        .unique([*ACCOUNT, "reference", "end"], keep="last", maintain_order=True)
        .drop("version")
    )


def _read_statement(content: bytes) -> pl.DataFrame:
    text = pl.String
    df = pl.read_csv(
        io.BytesIO(content),
        separator=";",
        encoding="iso-8859-1",
        quote_char=None,
        infer_schema=False,
    )
    if "DT_INI_EXERC" not in df.columns:
        df = df.with_columns(DT_INI_EXERC=pl.lit(None, text))
    code = pl.col("CD_CONTA").str.strip_chars()
    scale = pl.when(pl.col("ESCALA_MOEDA") == "MIL", ~code.str.starts_with("3.99"))
    return df.select(
        cvm_id=pl.col("CD_CVM").cast(pl.UInt32),
        is_consolidated=pl.col("GRUPO_DFP").str.starts_with("DF Consolidado"),
        statement=code.str.slice(0, 1),
        reference=pl.col("DT_REFER").str.to_date(),
        version=pl.col("VERSAO").cast(pl.Int32),
        begin=pl.col("DT_INI_EXERC").str.to_date(),
        end=pl.col("DT_FIM_EXERC").str.to_date(),
        code=code,
        name=pl.col("DS_CONTA")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
        .replace(SYNONYMS),
        is_fixed=pl.col("ST_CONTA_FIXA") == "S",
        value=(
            pl.col("VL_CONTA").cast(pl.Float64) * scale.then(1000).otherwise(1)
        ).round(2),
    )


def build_accounts(annual: pl.DataFrame, quarterly: pl.DataFrame) -> pl.DataFrame:
    """Combine annual and quarterly filings in a single long table."""
    annual = _latest_filing(_drop_empty_statements(annual))
    quarterly = _drop_empty_statements(quarterly)
    current = quarterly.filter(pl.col("end") == pl.col("reference"))
    # Fiscal year ends are already covered by the annual filings
    current = current.join(
        annual.select(*COMPANY, "end").unique(), on=[*COMPANY, "end"], how="anti"
    )

    is_flow = pl.col("begin").is_not_null()
    accounts = pl.concat(
        [
            annual.with_columns(is_annual=True),
            current.filter(~is_flow).with_columns(is_annual=False),
            _last_twelve_months(
                current.filter(is_flow), quarterly.filter(is_flow), annual
            ).with_columns(is_annual=False),
        ],
        how="diagonal",
    )
    translations = (
        pl.read_parquet(TRANSLATIONS)
        .rename({"pt": "name", "en": "account"})
        .unique("name", keep="first", maintain_order=True)
    )
    return (
        accounts.filter(pl.col("value") != 0)
        .join(translations, on="name", how="left")
        .select(
            *COMPANY,
            pl.col("end").alias("period_end"),
            "is_annual",
            "code",
            pl.col("account").fill_null(pl.col("name")),
            pl.col("name").alias("account_pt"),
            pl.col("is_fixed").alias("is_standard"),
            "value",
        )
        .sort(*COMPANY, "code", "period_end")
    )


def _drop_empty_statements(df: pl.DataFrame) -> pl.DataFrame:
    """Drop the statements filled with zeros by companies that don't have them."""
    return df.filter((pl.col("value") != 0).any().over(*STATEMENT, "reference", "end"))


def _latest_filing(df: pl.DataFrame) -> pl.DataFrame:
    """Each period is filed twice. Keep the last one, which may be restated."""
    return df.filter(
        pl.col("reference") == pl.col("reference").max().over(*STATEMENT, "end")
    )


def _last_twelve_months(
    current: pl.DataFrame, quarterly: pl.DataFrame, annual: pl.DataFrame
) -> pl.DataFrame:
    """Accounts that can't be matched in the three periods are left out."""
    keys = [*STATEMENT, "slot", "name"]
    # The comparative figures of the same filing: same accounts, already restated
    is_year_ago = (
        pl.col("end").dt.offset_by("1y").dt.month_end()
        == pl.col("reference").dt.month_end()
    )
    previous = _add_slot(quarterly.filter(is_year_ago)).select(
        *keys, "reference", year_begin="begin", previous="value"
    )
    last_annual = _add_slot(annual).select(
        *keys, year_begin="begin", year_end="end", annual="value"
    )
    return (
        _add_slot(current.filter(~pl.col("code").is_in(CASH_BALANCES)))
        .with_columns(year_end=pl.col("begin").dt.offset_by("-1d"))
        .join(previous, on=[*keys, "reference"])
        .join(last_annual, on=[*keys, "year_begin", "year_end"])
        .with_columns(
            value=(pl.col("value") + pl.col("annual") - pl.col("previous")).round(2)
        )
        .drop("slot", "year_begin", "year_end", "annual", "previous")
    )


def _add_slot(df: pl.DataFrame) -> pl.DataFrame:
    """Identify the place of an account in its statement.

    Companies often renumber their own accounts, so the parent is used instead of
    the code, unless there are accounts with the same name under that parent.
    """
    parent = pl.col("code").str.replace(r"\.\d+$", "")
    is_unique = pl.len().over(*STATEMENT, "reference", "end", parent, "name") == 1
    return df.with_columns(slot=pl.when(is_unique).then(parent).otherwise("code"))
