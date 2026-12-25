from dataclasses import dataclass
from enum import StrEnum, auto
from pathlib import Path


@dataclass(slots=True, kw_only=True, frozen=True)
class VolumeOptions:
    root: str = "/Volumes/workspace/default/raw_data"
    flights_folder: str = "flights"
    weather_folder: str = "weather"
    airports_folder: str = "airports"


@dataclass(slots=True, kw_only=True, frozen=True)
class RemoteFile:
    path: str
    size_bytes: int


@dataclass(slots=True, kw_only=True, frozen=True)
class WantedFile:
    local_path: Path
    volume_path: str
    size_bytes: int


class BlockerReason(StrEnum):
    PARTITION_NOT_IN_STORE = auto()
    PATH_FITS_NO_PARTITION = auto()


@dataclass(slots=True, kw_only=True, frozen=True)
class Blocker:
    path: str
    reason: BlockerReason


@dataclass(slots=True, kw_only=True, frozen=True)
class VolumePlan:
    uploads: tuple[WantedFile, ...] = ()
    deletions: tuple[RemoteFile, ...] = ()
    blockers: tuple[Blocker, ...] = ()
