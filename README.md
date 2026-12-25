# FlightDelayModel

Flight-delay collection and research. The collectors now write Zstandard Parquet
with a small SQLite ingestion manifest. Research notebooks read the validated
Parquet dataset.

## Setup

Use Python 3.14 and uv:

```sh
uv sync --locked
uv run flightdelay --help
```

## Collection

Collect an explicit batch, followed by its reference and weather data:

```sh
uv run flightdelay collect-flights --year 2026 --month 1
uv run flightdelay collect-airports
uv run flightdelay collect-weather --year 2025 --airport ATL
uv run flightdelay compact-weather --year 2025
uv run flightdelay ingest
uv run flightdelay audit
```

`collect-flights` downloads two BTS files for January 2018 onward. The
reporting-carrier file supplies the rows. The marketing-carrier file supplies the
marketing, operating, and code-share carrier fields. Rows are matched across the
two files on flight date, origin, destination, scheduled departure, operating
carrier, and flight number. Earlier months use the reporting-carrier file only.
Collection still uses the existing `flights` storage, manifest, and
`raw_ontime_flights` SQL view. The existing `flights.json` defines both source
schemas. Fields absent from a source are null; reporting-carrier fields are not
inferred from marketing or operating carrier codes.

A month is rejected, with nothing published, if the marketing file cannot be
downloaded or read, if a match key is duplicated in it, or if more than 1% of
rows are unmatched. Otherwise, unmatched rows are kept with empty marketing
columns, and the unmatched count is recorded in the manifest.

Completed historical batches are still skipped and retain their IDs. This change
applies to future downloads; it does not backfill marketing fields into existing
batches. `--force` can replace a downloaded batch, but migrated legacy-ID batches
remain protected from replacement.

Omit `--airport` to collect a year for every airport with coordinates. Each
completed airport/year is skipped on restart. `collect-weather` collects only
full years that have ended; a year still in progress is refused. HTTP errors,
including rate limits, stop the command; rerun later to resume. Requests have a
bounded timeout and do not wait indefinitely on rate limits. Use `--root PATH`
for a separate dataset.

`uv run flightdelay ingest` collects the current year's
weather through the last day of the latest stored flight month, and skips the
current year when no flight month is stored for it. Later runs extend that
partial year by fetching only the new days; a changed UTC offset refetches it
from January 1. Ended years are completed through December 31.

If restoring the original 2023–2025 SQLite snapshot, use the historical converter; do not
redownload it to populate Parquet. Conversion preserves the original sample IDs,
and notebook cutover follows parity validation. The examples above illustrate
the collection interface, not commands to run as part of setup. Airport and
weather collection require committed Parquet flight/reference data first; they
do not silently fall back to SQLite.

Each collection command accepts only its own options, given after the command
name; see `uv run flightdelay COMMAND --help`. For example:

```sh
uv run flightdelay collect-flights --year 2026 --month 1
```

## Storage and safe reruns

```text
data/
  raw/flights/year=YYYY/month=MM/GENERATION.parquet
  cleaned/flights/year=YYYY/month=MM/GENERATION.parquet
  raw/weather/year=YYYY/airport=AAA/GENERATION.parquet
  cleaned/weather/year=YYYY/airport=AAA/GENERATION.parquet
  raw/weather/year=YYYY/compacted/GENERATION.parquet
  cleaned/weather/year=YYYY/compacted/GENERATION.parquet
  raw/airports/GENERATION.parquet
  cleaned/airports/GENERATION.parquet
  metadata/ingestion.sqlite
```

Raw files contain parsed source records with provenance, rather than the
original ZIP/JSON payload bytes. Cleaned files add derived fields. The manifest
records source URLs and hashes, schemas, counts, checksums, publication status,
and weather timezone metadata. Weather times remain local; they are not
implicitly converted to UTC. Scheduled `2400` retains the existing hour-zero
behavior on the original flight date.

Writers validate both layers, read their values back, fsync files and directories,
then commit their paths together. A single publisher lock excludes competing
writes. A batch is complete only when its manifest entry and file metadata agree.
Every weather airport/year must contain the exact distinct local hourly grid
for its period. A year that has ended holds every hour, including 8,784 hours in
leap years. A year not yet over may hold only January 1 through a past end date.

Reruns skip completed batches. `--force` publishes a replacement generation
without appending duplicate rows. Old files remain to protect existing readers;
`audit` checks active checksums and reports unreferenced files and abandoned
staging entries. It does not delete them. An interrupted publication can be
retried; readers continue using the previous committed generation.

Weather compaction combines committed airport/year files, sorted by airport and
timestamp. If an airport is updated later, readers use the current airport files
until compaction is rerun, preventing stale results or double counting.

Fresh BTS downloads have batch-local `record_id` and `source_record_number`
fields, deterministic for the same CSV row order. Their `source_rowid` is null
because a downloaded
CSV cannot establish the original SQLite row ID. Historical conversion supplies
the original IDs. Collectors refuse to replace a migrated legacy-ID batch with a
new download; restore or reconvert it from the original database instead.

The default guards retain 5 GiB free space and limit a staged publication to
512 MiB. These protect individual writes, not the capacity for a full migration.
Full migration needs its own fresh capacity check.

## SQL access

Use committed manifest paths rather than globbing all generations:

```python
from contextlib import closing

from flightdelay.storage.analytics import create_views, open_analytics
from flightdelay.storage.store import create_store

store = create_store()
with closing(open_analytics(store)) as connection:
    create_views(store, connection)
    flights = connection.execute(
        "SELECT Year, Month, Origin, Dest FROM raw_ontime_flights LIMIT 10"
    ).fetchdf()
```

Views are `raw_ontime_flights`, `weather_hourly`, and `airports`. A connection
uses the generation snapshot captured when its views were created; create a new
connection to see later publications. The flight view exposes `rowid` as the
preserved legacy ID when available, otherwise the new batch-local record number.
This preserves existing historical `rowid % 10` samples after migration.
Globbing the raw/cleaned roots would also read retired generations and must be
avoided.

## Databricks

`uv run flightdelay ingest` and `python -m flightdelay.ingestion.run_all` do the
same work. They restore the stored state, collect the data, save the state,
upload the raw files of the whole local store to
`/Volumes/workspace/default/raw_data`, then start one existing Databricks job
and exit without waiting for it. Limits such as `--source` affect collection
only; the upload always covers the whole store.

The settings are read from the environment only. `DATABRICKS_HOST` or
`DATABRICKS_CONFIG_PROFILE` turns the upload on. With neither set, both the
upload and the job are skipped, even if `~/.databrickscfg` exists.
`DATABRICKS_PIPELINE_JOB_ID` is the job's numeric id. Without it, the upload runs
and the job is skipped. Nothing loads `.env` by itself, so load it for one run
with:

```sh
uv run --env-file .env flightdelay ingest
```

The job is made in Databricks, not in this repository. It must run the notebooks
`01_bronze_raw_data_ingestion`, `02_silver_transformations` and
`03_gold_feature_engineering`, in that order, each depending on the one before
it. Other tasks in the job are ignored. If the job does not meet this, it is not
started. The gold notebook saves `workspace.gold.flight_features`, one row per
flight.

The upload sends only the files the manifest names. For weather, that is the
yearly compacted file when it is current, otherwise that year's airport files.
A file already in the volume with the same size is not sent again. After the
uploads, other files in the flights, weather and airports folders are deleted.
If the volume holds a month, a weather year or an airport list that the local
store lacks, or a file in another layout, nothing is changed, the files are
listed, and the job is not started.

The printed report has a `databricks` part with the upload and the job, each
marked `done`, `skipped`, `held_back` or `failed`. After a failed collection, the
complete data is still uploaded and the job is held back. Any failure exits 1.

### State between runs

A new machine, such as a GitHub runner, starts empty. When Databricks is
configured, `ingest` first restores the state from
`/Volumes/workspace/default/raw_data/_state` and saves it after collecting. The
notebooks do not read this folder, and the raw upload does not touch it.

The state holds the raw and cleaned files, and one numbered manifest per save in
`manifests`. The highest number is the current state. Nothing in it is ever
deleted, so it grows by up to about 100 MB a month.

The stored state is the real copy. A computer with local data restores from it
like any other machine. Partitions only it has are kept and saved, and for a
partition both have, the stored version becomes current. No local file is
deleted.

The state is kept in Databricks because GitHub removes unused caches after
7 days and keeps artifacts of a public repository for 90 days at most. The
volume is private and uses the login the upload already needs.

To make the first copy, run this once, from the computer that has the data:

```sh
uv run --env-file .env flightdelay ingest --until 2025-12 --first-copy
```

It is refused if stored state exists, if the local store is empty, or if
Databricks is not configured.

If the restore fails or there is no stored state, nothing is collected, uploaded
or started. If the first copy was never made, make it as above. Otherwise fix the
cause in the report and run `ingest` again, and do not use `--first-copy` to get
past it.

If another run saved newer state first, the save is refused and the upload and
job are held back. Run `ingest` again: it restores the newer state and collects
what is still missing.

After any other failed save, the upload and job still run, and the report
exits 1. Run `ingest` again from the same machine, which still has the new data.
If a later run on another machine reports that the volume holds a month it
lacks, that is the month to save.

The report has a `state` part with `restore` and `save`. Run
`uv run flightdelay audit` to check every restored file against its checksum.

### Monthly run

`.github/workflows/gather.yml` runs `flightdelay ingest` on the 20th of each
month, and whenever it is started by hand:

```sh
gh workflow run gather.yml
```

It needs three repository secrets:

- `DATABRICKS_HOST`: the workspace URL, without a trailing slash.
- `DATABRICKS_TOKEN`: a personal access token for that workspace.
- `DATABRICKS_PIPELINE_JOB_ID`: the numeric id of the job.

Set each with `gh secret set NAME`, which prompts for the value. A run with a
missing secret fails before collecting anything. Make the first copy of the
state, described above, before the first run.

Only one run is active at a time, and a new one waits for it. A failed run shows
as failed in the Actions tab and can be rerun there: it restores the saved state
and collects what is still missing. The repository is public, so its run logs
are too. GitHub turns off schedules in a public repository after 60 days without
activity; turn the workflow on again in the Actions tab.

## Verification

```sh
uv run ruff check
uv run ruff format --check
uv run ty check
uv run pytest
uv build --wheel
```

Tests separate unit policies from filesystem/collector integration checks,
including abrupt-process crash recovery. Verify the current production data with:

```sh
uv run flightdelay audit
uv run python -m flightdelay.migration.notebooks --verify
```

These commands check committed file integrity and notebook sample distributions
without training models or modifying notebook outputs. Back up
`data/raw`, `data/cleaned`, and `data/metadata` together for recovery.
