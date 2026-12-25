"""Restore the stored state into a local store."""

import logging
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from flightdelay.databricks.errors import VolumeAction
from flightdelay.databricks.services import translate_failures
from flightdelay.databricks.state import (
    StateFiles,
    StateOptions,
    StateVersion,
    read_latest_state,
)
from flightdelay.storage.errors import StorageSpaceError
from flightdelay.storage.schemas import FileInfo
from flightdelay.storage.store import Store
from flightdelay.storage.transfer import adopt_records, find_missing_files, place_file

logger = logging.getLogger(__name__)


class NoStoredStateError(Exception):
    def __init__(self, *, path: str) -> None:
        super().__init__(f"no stored state was found in {path}")
        self.path = path


@dataclass(slots=True, kw_only=True, frozen=True)
class TransferOptions:
    workers: int = 8
    progress_interval: int = 250


@dataclass(slots=True, kw_only=True, frozen=True)
class RestoreResult:
    version: StateVersion
    downloaded: int
    already_present: int


def get_state_path(info: FileInfo, options: StateOptions) -> str:
    return f"{options.root}/{info.relative_path}"


@dataclass(slots=True, kw_only=True, frozen=True)
class FileDownload:
    store: Store
    files: StateFiles
    folder: Path
    options: StateOptions
    stopped: Event

    def __call__(self, info: FileInfo) -> None:
        if self.stopped.is_set():
            return
        path = get_state_path(info, self.options)
        staged = self.folder.joinpath(info.relative_path.replace("/", "_"))
        try:
            with translate_failures(VolumeAction.DOWNLOAD, path):
                self.files.download_to(path, str(staged))
            place_file(self.store, info, staged)
        except BaseException:
            self.stopped.set()
            raise


def check_free_space(store: Store, missing: tuple[FileInfo, ...]) -> None:
    required = sum(info.size_bytes for info in missing) + store.options.min_free_bytes
    free = shutil.disk_usage(store.options.root).free
    if free < required:
        raise StorageSpaceError(available=free, required=required)


def download_files(
    store: Store,
    files: StateFiles,
    missing: tuple[FileInfo, ...],
    options: StateOptions,
    transfer: TransferOptions,
) -> None:
    stopped = Event()
    with (
        TemporaryDirectory(dir=store.options.root.joinpath(".staging")) as folder,
        ThreadPoolExecutor(max_workers=transfer.workers) as pool,
    ):
        download = FileDownload(
            store=store,
            files=files,
            folder=Path(folder),
            options=options,
            stopped=stopped,
        )
        futures = [pool.submit(download, info) for info in missing]
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                future.result()
                if done % transfer.progress_interval == 0:
                    logger.info("downloaded %d of %d files", done, len(missing))
        finally:
            stopped.set()


def restore_state(
    store: Store,
    files: StateFiles,
    options: StateOptions | None = None,
    transfer: TransferOptions | None = None,
) -> RestoreResult:
    settings = options if options is not None else StateOptions()
    version = read_latest_state(files, settings)
    if version is None:
        raise NoStoredStateError(path=settings.root)
    missing = find_missing_files(store, version.records)
    check_free_space(store, missing)
    logger.info(
        "restoring state %d: %d files, %.1f MB to download",
        version.number,
        len(missing),
        sum(info.size_bytes for info in missing) / 1_000_000,
    )
    download_files(store, files, missing, settings, transfer or TransferOptions())
    adopt_records(store, version.records)
    result = RestoreResult(
        version=version,
        downloaded=len(missing),
        already_present=2 * len(version.records) - len(missing),
    )
    logger.info(
        "restored state %d: %d files downloaded, %d already present",
        version.number,
        result.downloaded,
        result.already_present,
    )
    return result
