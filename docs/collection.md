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
