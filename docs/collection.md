# Collection

Collect an explicit batch, followed by its reference and weather data:

```sh
uv run flightdelay collect-flights --year 2026 --month 1
uv run flightdelay collect-airports
uv run flightdelay collect-weather --year 2025 --airport ATL
uv run flightdelay compact-weather --year 2025
uv run flightdelay ingest
uv run flightdelay audit
```

`collect-flights` and `ingest` do not download flights from BTS. To collect
flights, they read one month of the shared BTS marketing-carrier file from
`on_time/year=YYYY/month=MM/` (`data.parquet` and `record.json`), by default in
the Databricks volume `/Volumes/workspace/raw/bts`, through the Databricks
login. `--shared-root PATH` reads the same layout from a local or mounted folder
instead:

```sh
uv run flightdelay collect-flights --year 2024 --month 8 --shared-root PATH
uv run flightdelay collect-airports --shared-root PATH
uv run flightdelay ingest --shared-root PATH
```

`collect-airports` and `ingest` take the airport codes from the origins and
destinations in the published shared months, and `ingest` also takes the current
year's weather end date from them. A run needs access to the shared months even
when nothing is new.

With the Databricks upload on (see [Automation](automation.md#upload-and-job)),
`ingest` does not collect flights and reports them as skipped. `collect-flights`
still collects them.

`Reporting_Airline`, `DOT_ID_Reporting_Airline`, `IATA_CODE_Reporting_Airline`
and `Flight_Number_Reporting_Airline` are filled from the operating-carrier
columns, only for airlines that filed as reporting carriers that year, and are
empty on every other flight. No rows are dropped. The yearly airline table is in
`src/flightdelay/ingestion/on_time/carriers.py`. A year that is not in the table,
which includes every year before 2023, fails before anything is read.

A month is rejected, with nothing published, if its checksum, row count, columns
or types differ from its record or from the schema in this repository. A month with no
record is reported as `not_published`. A missing shared folder or volume is a
failure. The manifest records the BTS URL, both checksums, the download time and
the shared path.

Completed batches are still skipped and retain their IDs; existing batches are
not reloaded. `--force` can replace a batch, but migrated legacy-ID batches
remain protected from replacement.

Omit `--airport` to collect a year for every airport with coordinates. Each
completed airport/year is skipped on restart. `collect-weather` collects only
full years that have ended; a year still in progress is refused. HTTP errors,
including rate limits, stop the command; rerun later to resume. Requests have a
bounded timeout and do not wait indefinitely on rate limits. Use `--root PATH`
for a separate dataset.

`uv run flightdelay ingest` collects the current year's
weather through the last day of the latest published shared month of that year,
and skips the current year when no month of it is published. Later runs extend
that partial year by fetching only the new days; a changed UTC offset refetches
it from January 1. Ended years are completed through December 31.

If restoring the original 2023–2025 SQLite snapshot, use the historical converter; do not
redownload it to populate Parquet. Conversion preserves the original sample IDs,
and notebook cutover follows parity validation. The examples above illustrate
the collection interface, not commands to run as part of setup. Airport
collection requires published shared months, and weather collection requires
committed Parquet airport data first; they do not silently fall back to SQLite.

Each collection command accepts only its own options, given after the command
name; see `uv run flightdelay COMMAND --help`. For example:

```sh
uv run flightdelay collect-flights --year 2026 --month 1
```
