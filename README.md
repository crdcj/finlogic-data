# finlogic-data

Daily datasets for [FinLogic](https://github.com/crdcj/FinLogic), built from the filings
published by [CVM](https://dados.cvm.gov.br) and the prices published by
[B3](https://www.b3.com.br).

| Release | Files | Used by | Code |
| --- | --- | --- | --- |
| `data-YYYY-MM-DD` | `accounts.parquet`, `companies.parquet` | FinLogic >= 0.9 | `finlogic_data/` |
| `latest`, `silver` | `financials.parquet`, `trades.parquet`, `language.parquet` | FinLogic < 0.9 | `src/`, `update.py` |

The datasets are only published if they pass the checks in `finlogic_data/validation.py`.
The last 30 are kept. The columns are described in `finlogic.accounts` and
`finlogic.companies`.

To build them locally, put CVM's `dfp_*.zip` and `itr_*.zip` files in a folder and run:

```sh
uv run python -m finlogic_data FILINGS_FOLDER OUTPUT_FOLDER
```
