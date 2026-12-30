# Storage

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

Weather compaction combines committed airport/year files, sorted by airport and
timestamp. If an airport is updated later, readers use the current airport files
until compaction is rerun, preventing stale results or double counting.

Flight months read from the shared files have batch-local `record_id` and
`source_record_number` fields, deterministic for the same row order. Their
`source_rowid` is null because a shared file cannot establish the original SQLite row ID. Historical conversion supplies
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

## Gold table on your computer

A normal run does not download the gold table. To copy it here, run:

```sh
uv run --env-file .env python -m flightdelay.databricks.export
```

The warehouse writes the table as compressed Parquet into the
`workspace.gold.exports` volume. The command downloads those files and joins
them into `data/gold/flight_features.parquet`:

```python
import pyarrow.parquet as pq

table = pq.read_table("data/gold/flight_features.parquet", columns=["origin", "dest"])
```

Run the same command again to resume an interrupted download. It does nothing
when your copy already matches the table. The previous file stays until the new
one is complete, so a refresh needs room for about three times its size.
`--table` picks another table, `--folder` another folder, and `--warehouse-id` a
SQL warehouse when the workspace has more than one.
