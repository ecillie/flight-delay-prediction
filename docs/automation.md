# Automation

## Monthly run

`.github/workflows/gather.yml` runs `flightdelay ingest` on the 20th of each
month, and whenever it is started by hand:

```sh
gh workflow run gather.yml
```

Only one run is active at a time, and a new one waits for it. A failed run shows
as failed in the Actions tab and can be rerun there: it restores the saved state
and collects what is still missing, except flights. The repository is public, so
its run logs are too. GitHub turns off schedules in a public repository after 60 days without
activity; turn the workflow on again in the Actions tab.

## Repository secrets

It needs four repository secrets:

- `DATABRICKS_HOST`: the workspace URL, without a trailing slash.
- `DATABRICKS_CLIENT_ID`: the application id of a service principal.
- `DATABRICKS_CLIENT_SECRET`: an OAuth secret of that service principal.
- `DATABRICKS_PIPELINE_JOB_ID`: the numeric id of the job.

Set each with `gh secret set NAME`, which prompts for the value. A run with a
missing secret fails before collecting anything. Make the [first copy of the
state](recovery.md#state-between-runs) before the first run.

The service principal needs `USE CATALOG` on `workspace`, `USE SCHEMA` on
`workspace.default`, `READ VOLUME` and `WRITE VOLUME` on
`workspace.default.raw_data`, and `Can Manage Run` on the job. To read the
shared flight files it also needs `USE SCHEMA` on `workspace.raw` and
`READ VOLUME` on the volume `workspace.raw.bts`. Airport codes and the current
year's weather end date come from the shared months, so a run needs that access
even when nothing is new.

## Upload and job

With Databricks configured, `ingest` keeps no data on your computer. It works in
a temporary folder that is deleted when the run ends, so `--root` is not used. A
saved partition is not collected again, and a saved file is downloaded only when
a step has to read it. `--first-copy` is the exception: it reads `--root`.

With the upload on, `ingest` does not collect flights, whether or not it is given
`--source flights` or `--first-copy`, and reports `flights` as skipped. It still
reads the shared months, for the airport codes and the current year's weather end
date, from the volume `workspace.raw.bts` with the same Databricks login, or from
a folder given with `--shared-root`; see [Collection](collection.md). It never
writes there.

`uv run flightdelay ingest` and `python -m flightdelay.ingestion.run_all` do the
same work. They read the stored state, collect what it lacks, save the state,
upload the raw weather and airport files of the whole store to
`/Volumes/workspace/default/raw_data`, then start one existing Databricks job
and exit without waiting for it. Limits such as `--source` affect collection
only; the upload always covers all weather and airports in the store. The saved
state and the upload do not include flights, and flight files already on the
volume are left alone.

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

The job's bronze step makes `workspace.bronze.flights` a view over the shared
monthly files in `/Volumes/workspace/raw/bts/on_time`, not over the uploaded
files, and stores no copy of the flights. Weather and airports are still written
as tables. Whoever the job runs as needs `USE CATALOG` on `workspace`, `USE
SCHEMA` on `workspace.raw` and `READ VOLUME` on `workspace.raw.bts`. Before the
job runs, the shared months must hold every month from 2023 on: the view covers
the months published when the step ran and does not check for gaps.

Each run replaces the view, so a newly published month appears after the next
run. The files are read when the view is queried: a corrected month shows at
once, and a removed one makes queries fail until the step runs again.
`_ingested_at` is the time the step last replaced the view.

`workspace.bronze.flights` used to be a table. The step never drops anything, and
it fails while a table holds that name. Before importing this version of
`01_bronze_raw_data_ingestion`, get the owner's approval and drop the table once:

```sql
DROP TABLE workspace.bronze.flights;
```

The upload sends only the files the manifest names. For weather, that is the
yearly compacted file when it is current, otherwise that year's airport files.
A file already in the volume with the same size is not sent again. After the
uploads, other files in the weather and airports folders are deleted. If those
folders hold a weather year or an airport list that the local store lacks, or a
file in another layout, nothing is changed, the files are listed, and the job is
not started.

The logged report has a `databricks` part with the upload and the job, each
marked `done`, `skipped`, `held_back` or `failed`. After a failed collection, the
complete data is still uploaded and the job is held back. Any failure exits 1.
