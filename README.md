# FlightDelayModel

Flight-delay collection and research. BTS flight, airport and weather data is
stored as Parquet with a SQLite ingestion manifest and read by research notebooks.
GitHub Actions delivers weather and airport data to Databricks each month.

## Quick start

Run commands from the repository root. You need Python 3.14 and
[uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run flightdelay --help
uv run flightdelay ingest
```

`ingest` collects what is missing from January 2023 on. With Databricks
configured it also restores and saves state, uploads and starts the job, and does
not collect flights; see [Automation](docs/automation.md).

Check the code with:

```sh
uv run ruff check
uv run ruff format --check
uv run ty check
uv run pytest
uv build --wheel
```

## Logs

Each command logs to the terminal as text on stderr, and to
`.logs/flightdelay-YYYY-MM-DD.log` in the folder you run it from. Git ignores
`.logs/`. Set `FLIGHTDELAY_LOG_DIR` to write the files to another folder.

The file holds one JSON object per line, with these fields:

| Field | Holds |
| --- | --- |
| `time` | Local time with its UTC offset |
| `level` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `service` | The part of the pipeline, such as `ingestion` or `databricks`; may be null |
| `service_type` | The source or step, such as `flights` or `upload`; may be null |
| `msg` | The message |
| `run_id` | The same for every line from one run |
| `logger`, `line` | The module and line that logged it |

Some lines add fields of their own, such as `report`, `rows` or
`duration_seconds`. An error logged with its traceback adds `error_type` and
`traceback`. A rejected command line is filed as an `ERROR` with the
`arguments` it was given.

Reports go to the log, so a command writes nothing to stdout. Debug messages are
always in the file and show on the terminal only with `--debug`.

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
| `docs/` | Documentation |
| `papers/` | [Working paper](papers/Flight_Delays_Prediction_Working_Paper.ipynb) |
| `data/` | Collected data. Not in Git. |
