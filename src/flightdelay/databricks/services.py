"""Bring the Databricks raw volume level with the local store."""

from collections.abc import Generator, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import requests
from databricks.sdk.errors import DatabricksError, NotFound
from databricks.sdk.service.files import DirectoryEntry

from flightdelay.databricks.domain import RemoteFile, VolumeOptions, WantedFile
from flightdelay.databricks.errors import (
    VolumeAction,
    VolumeBlockedError,
    VolumeMismatchError,
    VolumeRequestError,
)
from flightdelay.databricks.policy import list_wanted_files, plan_volume_changes
from flightdelay.storage.store import Store


@runtime_checkable
class ListingFiles(Protocol):
    def list_directory_contents(
        self, directory_path: str
    ) -> Iterable[DirectoryEntry]: ...


@runtime_checkable
class VolumeFiles(ListingFiles, Protocol):
    def create_directory(self, directory_path: str) -> None: ...

    def upload_from(
        self, file_path: str, source_path: str, *, overwrite: bool | None = None
    ) -> object: ...

    def delete(self, file_path: str) -> None: ...


@dataclass(slots=True, kw_only=True, frozen=True)
class VolumeUploadResult:
    uploaded: int
    deleted: int
    already_present: int


@contextmanager
def translate_failures(action: VolumeAction, path: str) -> Generator[None]:
    try:
        yield
    except (DatabricksError, requests.RequestException, TimeoutError) as err:
        raise VolumeRequestError(action=action, path=path, error=err) from err


def list_entries(
    files: ListingFiles, path: str, *, absent_is_empty: bool
) -> tuple[DirectoryEntry, ...]:
    entries: list[DirectoryEntry] = []
    with translate_failures(VolumeAction.LIST, path):
        try:
            entries.extend(files.list_directory_contents(path))
        except NotFound:
            if not absent_is_empty or len(entries) > 0:
                raise
    return tuple(entries)


def walk_folder(
    files: ListingFiles, path: str, *, absent_is_empty: bool = False
) -> Iterator[DirectoryEntry]:
    for entry in list_entries(files, path, absent_is_empty=absent_is_empty):
        if not entry.is_directory:
            yield entry
            continue
        yield from walk_folder(files, (entry.path or "").rstrip("/"))


def list_volume_files(
    files: VolumeFiles, options: VolumeOptions
) -> tuple[RemoteFile, ...]:
    folders = (
        options.flights_folder,
        options.weather_folder,
        options.airports_folder,
    )
    return tuple(
        RemoteFile(
            path=(entry.path or "").removeprefix(f"{options.root}/"),
            size_bytes=entry.file_size or 0,
        )
        for folder in folders
        for entry in walk_folder(
            files, f"{options.root}/{folder}", absent_is_empty=True
        )
    )


def fetch_uploads(store: Store, uploads: tuple[WantedFile, ...]) -> None:
    paths = {file.local_path for file in uploads}
    store.fetch(
        tuple(
            record
            for record in store.manifest.records()
            if store.resolve(record.raw.relative_path) in paths
        )
    )


def upload_files(
    files: VolumeFiles, uploads: tuple[WantedFile, ...], options: VolumeOptions
) -> None:
    created: set[str] = set()
    for file in uploads:
        target = f"{options.root}/{file.volume_path}"
        folder = target.rpartition("/")[0]
        if folder not in created:
            with translate_failures(VolumeAction.CREATE_DIRECTORY, folder):
                files.create_directory(folder)
            created.add(folder)
        with translate_failures(VolumeAction.UPLOAD, target):
            files.upload_from(target, str(file.local_path), overwrite=True)


def delete_files(
    files: VolumeFiles, deletions: tuple[RemoteFile, ...], options: VolumeOptions
) -> None:
    for file in deletions:
        target = f"{options.root}/{file.path}"
        with translate_failures(VolumeAction.DELETE, target):
            files.delete(target)


def find_differing_paths(
    wanted: tuple[WantedFile, ...], listed: tuple[RemoteFile, ...]
) -> tuple[str, ...]:
    expected = {(file.volume_path, file.size_bytes) for file in wanted}
    actual = {(file.path, file.size_bytes) for file in listed}
    return tuple(sorted({path for path, _ in expected ^ actual}))


def upload_store(
    store: Store, files: VolumeFiles, options: VolumeOptions | None = None
) -> VolumeUploadResult:
    settings = options if options is not None else VolumeOptions()
    wanted = list_wanted_files(store)
    plan = plan_volume_changes(wanted, list_volume_files(files, settings), settings)
    if len(plan.blockers) > 0:
        raise VolumeBlockedError(blockers=plan.blockers)
    fetch_uploads(store, plan.uploads)
    upload_files(files, plan.uploads, settings)
    delete_files(files, plan.deletions, settings)
    differing = find_differing_paths(wanted, list_volume_files(files, settings))
    if len(differing) > 0:
        raise VolumeMismatchError(paths=differing)
    return VolumeUploadResult(
        uploaded=len(plan.uploads),
        deleted=len(plan.deletions),
        already_present=len(wanted) - len(plan.uploads),
    )
