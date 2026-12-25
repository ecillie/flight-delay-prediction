# FlightDelayModel

Flight-delay collection and research. BTS flight, airport and weather data is
stored as Parquet with a SQLite ingestion manifest, delivered to Databricks each
month by GitHub Actions, and read by research notebooks.

## Quick start

Run commands from the repository root. You need Python 3.14 and
[uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run flightdelay --help
uv run flightdelay ingest
```

`ingest` collects what is missing from January 2023 on. With Databricks
configured it also restores and saves state, uploads and starts the job; see
[Automation](docs/automation.md).

Check the code with:

```sh
uv run ruff check
uv run ruff format --check
uv run ty check
uv run pytest
uv build --wheel
```

## Where to look

| For | Read |
| --- | --- |
| Collection commands and sources | [Collection](docs/collection.md) |
| Files, manifest and SQL views | [Storage](docs/storage.md) |
| Monthly workflow, secrets and Databricks | [Automation](docs/automation.md) |
| Reruns, stored state and backups | [Recovery](docs/recovery.md) |
| Records from the data migration | [Data validation](docs/data-validation/) |

## Repository map

| Path | Holds |
| --- | --- |
| `src/flightdelay/` | Pipeline code and the `flightdelay` command |
| `src/flightdelay/cleaning/`, `models/`, `robustness_checks/`, `visualizations/` | Placeholders for later stages |
| `tests/` | Tests |
| `Databricks/notebooks/` | Bronze, silver and gold notebooks |
| `.github/workflows/` | Monthly gathering workflow |
| `sql/` | SQL scripts |
| `docs/` | Documentation |
| `papers/` | [Working paper](papers/Flight_Delays_Prediction_Working_Paper.ipynb) |
| `data/` | Collected data. Not in Git. |
