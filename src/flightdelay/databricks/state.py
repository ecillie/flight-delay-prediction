"""Numbered manifest copies in the Databricks state folder."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from operator import attrgetter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, ValidationError

from flightdelay.databricks.errors import (
    ManifestUnreadableError,
    NewerStateError,
    VolumeAction,
    VolumeRequestError,
)
from flightdelay.databricks.services import (
    ListingFiles,
    list_entries,
    translate_failures,
)
from flightdelay.storage.domain import Dataset
from flightdelay.storage.schemas import PartitionRecord


@runtime_checkable
class StateFiles(ListingFiles, Protocol):
    def create_directory(self, directory_path: str) -> None: ...

    def upload_from(
        self, file_path: str, source_path: str, *, overwrite: bool | None = None
    ) -> object: ...

    def download_to(self, file_path: str, destination: str) -> object: ...


@dataclass(slots=True, kw_only=True, frozen=True)
class StateOptions:
    root: str = "/Volumes/workspace/default/raw_data/_state"
    manifests_folder: str = "manifests"
    schema_version: int = 1

    @property
    def manifests_path(self) -> str:
        return f"{self.root}/{self.manifests_folder}"


@dataclass(slots=True, kw_only=True, frozen=True)
class StateVersion:
    number: int
    records: tuple[PartitionRecord, ...]


class StateManifest(BaseModel):
    model_config = ConfigDict(frozen=True)
    schema_version: int
    records: tuple[PartitionRecord, ...]


def select_state_records(
    records: Iterable[PartitionRecord],
) -> tuple[PartitionRecord, ...]:
    return tuple(record for record in records if record.dataset != Dataset.FLIGHTS)


def get_manifest_name(number: int) -> str:
    return f"{number:08d}.json"


def find_latest_number(files: StateFiles, options: StateOptions) -> int | None:
    entries = list_entries(files, options.manifests_path, absent_is_empty=True)
    names = (
        (entry.path or "").rpartition("/")[2]
        for entry in entries
        if not entry.is_directory
    )
    return max(
        (
            int(name.removesuffix(".json"))
            for name in names
            if re.fullmatch(r"[0-9]{8}\.json", name)
        ),
        default=None,
    )


def read_state(files: StateFiles, number: int, options: StateOptions) -> StateVersion:
    name = get_manifest_name(number)
    path = f"{options.manifests_path}/{name}"
    with TemporaryDirectory() as folder:
        target = Path(folder).joinpath(name)
        with translate_failures(VolumeAction.DOWNLOAD, path):
            files.download_to(path, str(target))
        content = target.read_bytes()
    try:
        manifest = StateManifest.model_validate_json(content)
    except ValidationError as err:
        raise ManifestUnreadableError(name=name) from err
    if manifest.schema_version != options.schema_version:
        raise ManifestUnreadableError(name=name)
    records = select_state_records(manifest.records)
    return StateVersion(number=number, records=records)


def read_latest_state(
    files: StateFiles, options: StateOptions | None = None
) -> StateVersion | None:
    settings = options if options is not None else StateOptions()
    number = find_latest_number(files, settings)
    if number is None:
        return None
    return read_state(files, number, settings)


def number_is_taken(files: StateFiles, number: int, options: StateOptions) -> bool:
    try:
        latest = find_latest_number(files, options)
    except VolumeRequestError:
        return False
    return latest is not None and latest >= number


def create_manifest(
    files: StateFiles, version: StateVersion, options: StateOptions
) -> bool:
    name = get_manifest_name(version.number)
    path = f"{options.manifests_path}/{name}"
    manifest = StateManifest(
        schema_version=options.schema_version, records=version.records
    )
    with translate_failures(VolumeAction.CREATE_DIRECTORY, options.manifests_path):
        files.create_directory(options.manifests_path)
    with TemporaryDirectory() as folder:
        source = Path(folder).joinpath(name)
        source.write_text(manifest.model_dump_json(), encoding="utf-8")
        try:
            with translate_failures(VolumeAction.UPLOAD, path):
                files.upload_from(path, str(source), overwrite=False)
        except VolumeRequestError:
            if not number_is_taken(files, version.number, options):
                raise
            return False
    return True


def add_state(
    files: StateFiles,
    records: Iterable[PartitionRecord],
    *,
    after: int | None,
    options: StateOptions | None = None,
) -> StateVersion:
    settings = options if options is not None else StateOptions()
    version = StateVersion(
        number=1 if after is None else after + 1,
        records=tuple(sorted(records, key=attrgetter("dataset", "partition_key"))),
    )
    if create_manifest(files, version, settings):
        return version
    if read_state(files, version.number, settings) != version:
        raise NewerStateError(number=version.number)
    return version
