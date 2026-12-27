"""Rules used to choose and adjust the values of financials.parquet."""

from datetime import date

import polars as pl
import pytest

from src import p1_cvm as p1
from src import p2_financials as p2

A24, A25 = date(2024, 12, 31), date(2025, 12, 31)
Q25, Q26 = date(2025, 9, 30), date(2026, 9, 30)


def row(end, code, value, *, name="Receita", annual=False, reference=None, begin=None):
    return {
        "name_id": "EMPRESA SA",
        "cvm_id": 1,
        "tax_id": "00",
        "is_annual": annual,
        "is_consolidated": True,
        "period_reference": reference or end,
        "period_begin": begin or date(end.year, 1, 1),
        "period_end": end,
        "acc_code": code,
        "acc_name": name,
        "acc_value": float(value),
    }


@pytest.fixture
def build(tmp_path, monkeypatch):
    """Write the rows to a temporary silver cache and build the final table."""

    def _build(rows):
        schema = {"cvm_id": pl.UInt32}
        df = pl.DataFrame(rows, schema_overrides=schema).with_columns(
            pl.col(pl.String).cast(pl.Categorical)
        )
        df.filter("is_annual").write_parquet(tmp_path / "dfp.parquet")
        df.filter(~pl.col("is_annual")).write_parquet(tmp_path / "itr.parquet")
        monkeypatch.setattr(p2, "PROCESSED_GLOB_DFP", str(tmp_path / "dfp*.parquet"))
        monkeypatch.setattr(p2, "PROCESSED_GLOB_ITR", str(tmp_path / "itr*.parquet"))
        return p2.build_financials_df().with_columns(
            pl.col("acc_code", "acc_name").cast(pl.String)
        )

    return _build


def flows(code, name, quarter, annual, previous, *, annual_name=None):
    return [
        row(Q26, code, quarter, name=name),
        row(A25, code, annual, name=annual_name or name, annual=True),
        row(Q25, code, previous, name=name, reference=Q26),
    ]


BASE = flows("3.01", "Receita", 90, 100, 70)


def last_quarter(df, code):
    found = df.filter(pl.col("period_end") == Q26, pl.col("acc_code") == code)
    return found.select("acc_value", "is_ltm").rows()


def test_ltm_formula(build):
    df = build(BASE)
    assert last_quarter(df, "3.01") == [(120, True)]
    assert df.filter(pl.col("period_end") == Q25)["is_ltm"].to_list() == [False]
    assert df.filter("is_annual")["is_ltm"].to_list() == [None]


@pytest.mark.parametrize(
    ("quarter", "annual", "previous", "expected"),
    [(5, 0, 0, 5), (0, 8, 3, 5), (5, 8, 0, 13), (5, 0, 3, 2)],
)
def test_zero_values_are_part_of_the_ltm(build, quarter, annual, previous, expected):
    df = build(BASE + flows("3.10", "Descontinuadas", quarter, annual, previous))
    assert last_quarter(df, "3.10") == [(expected, True)]


def test_no_ltm_without_the_annual_statement(build):
    # Balance sheet only, as in a company that has just started to consolidate
    df = build([BASE[0], BASE[2], row(A25, "1", 10, name="Ativo", annual=True)])
    assert last_quarter(df, "3.01") == [(90, False)]


def test_code_reused_by_another_account_is_not_summed(build):
    df = build(
        BASE + flows("6.01.01", "Depreciação", 5, 8, 3, annual_name="Não controladores")
    )
    assert last_quarter(df, "6.01.01") == [(5, False)]


def test_unknown_ltm_is_flagged_even_if_the_quarter_is_zero(build):
    df = build(
        BASE + flows("6.01.01", "Depreciação", 0, 8, 3, annual_name="Não controladores")
    )
    assert last_quarter(df, "6.01.01") == [(0, False)]


def test_account_is_found_when_its_code_changes(build):
    rows = flows("6.01.01", "Aquisição da controlada", 5, 0, 3)
    rows[1] = row(A25, "6.01.02", 8, name="Aquisicao de Controlada", annual=True)
    assert last_quarter(build(BASE + rows), "6.01.01") == [(10, True)]


def test_newest_report_wins_even_if_restated_to_zero(build):
    df = build(
        [
            *BASE,
            row(A24, "3.02", -50, name="Custo", annual=True),
            row(A24, "3.02", 0, name="Custo", annual=True, reference=A25),
            row(A24, "3.03", 40, name="Bruto", annual=True),
            row(A24, "3.03", 45, name="Bruto", annual=True, reference=A25),
        ]
    )
    annual = df.filter(pl.col("period_end") == A24)
    assert annual.select("acc_code", "acc_value").rows() == [("3.03", 45)]


def test_one_year_before_keeps_month_ends():
    dates = pl.DataFrame(
        {"d": [date(2025, 2, 28), date(2024, 2, 29), date(2026, 3, 15)]}
    )
    assert dates.select(p2.one_year_before(pl.col("d")))["d"].to_list() == [
        date(2024, 2, 29),
        date(2023, 2, 28),
        date(2025, 3, 15),
    ]


def raw_row(code, value, end="2025-12-31"):
    return {
        "DENOM_CIA": "EMPRESA SA",
        "CD_CVM": 1,
        "CNPJ_CIA": "00",
        "VERSAO": 1,
        "DT_REFER": date(2025, 12, 31),
        "DT_INI_EXERC": date.fromisoformat(end).replace(month=1, day=1),
        "DT_FIM_EXERC": date.fromisoformat(end),
        "ORDEM_EXERC": "ÚLTIMO",
        "CD_CONTA": code,
        "DS_CONTA": "Conta",
        "ST_CONTA_FIXA": "S",
        "VL_CONTA": float(value),
        "GRUPO_DFP": "DF Consolidado - Demonstração do Resultado",
        "MOEDA": "REAL",
        "ESCALA_MOEDA": "MIL",
    }


def test_zeros_are_kept_but_not_the_ones_from_an_empty_statement():
    df = p1.process_df(
        pl.DataFrame(
            [
                raw_row("3.01", 7),
                raw_row("3.02", 0),
                raw_row("3.01", 0, "2024-12-31"),
                raw_row("3.02", 0, "2024-12-31"),
            ]
        ),
        "dfp_cia_aberta_DRE_con_2025.csv",
    )
    assert df.select("period_end", "acc_value").rows() == [(A25, 0), (A25, 7000)]


def test_silver_files_without_zeros_are_processed_again(tmp_path, monkeypatch):
    monkeypatch.setattr(p1, "PROCESSED_DIR", tmp_path)
    pl.DataFrame({"acc_value": [1.0, 2.0]}).write_parquet(tmp_path / "old.parquet")
    pl.DataFrame({"acc_value": [1.0, 0.0]}).write_parquet(tmp_path / "new.parquet")
    assert [path.name for path in p1.get_processed_paths()] == ["new.parquet"]
