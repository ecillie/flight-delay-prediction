# Recovery

## Reruns and interrupted writes

Reruns skip completed batches. `--force` publishes a replacement generation
without appending duplicate rows. Old files remain to protect existing readers;
`audit` checks active checksums and reports unreferenced files and abandoned
staging entries. It does not delete them. An interrupted publication can be
retried; readers continue using the previous committed generation.

## State between runs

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

## Local backup and checks

Back up `data/raw`, `data/cleaned`, and `data/metadata` together. Check committed
file integrity and notebook sample distributions with:

```sh
uv run flightdelay audit
uv run python -m flightdelay.migration.notebooks --verify
```

Neither command trains a model or changes notebook outputs.
