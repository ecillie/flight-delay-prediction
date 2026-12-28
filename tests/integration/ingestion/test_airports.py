import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
from conftest import SharedFolder

from flightdelay.ingestion.airports.services import collect_airports
from flightdelay.ingestion.airports.transforms import prepare_airport_pair
from flightdelay.ingestion.common.domain import Downloader, RequestParams
from flightdelay.ingestion.on_time.shared import FolderFiles, SharedSource
from flightdelay.storage.domain import Dataset, Partition
from flightdelay.storage.errors import MissingDatasetError
from flightdelay.storage.schemas import PartitionRecord
from flightdelay.storage.store import Store
from flightdelay.storage.util import file_hash


@dataclass(slots=True, kw_only=True, frozen=True)
class RecordingDownloader:
    payload: bytes
    urls: list[str] = field(default_factory=list)

    def fetch(self, url: str, params: RequestParams | None = None) -> bytes:
        self.urls.append(url)
        return self.payload


@dataclass(slots=True, kw_only=True, frozen=True)
class RecordingFiles:
    fetched: list[str] = field(default_factory=list)
    files: FolderFiles = field(default_factory=FolderFiles)

    @property
    def data_months(self) -> list[str]:
        return [
            "/".join(Path(path).parent.parts[-2:])
            for path in self.fetched
            if path.endswith("data.parquet")
        ]

    def list_names(self, folder: str) -> frozenset[str]:
        return self.files.list_names(folder)

    def fetch(self, path: str, staging: Path) -> Path:
        self.fetched.append(path)
        return self.files.fetch(path, staging)


@dataclass(slots=True, kw_only=True, frozen=True)
class RecordingFolder:
    folder: SharedFolder
    files: RecordingFiles = field(default_factory=RecordingFiles)

    def open(self) -> SharedSource:
        return SharedSource(files=self.files, options=self.folder.options)


def hash_month(folder: SharedFolder, month: int) -> str:
    path = Path(folder.options.months_path).joinpath(
        "year=2023", f"month={month:02d}", folder.options.data_name
    )
    return file_hash(path)


def route_frame(frame: pd.DataFrame, origin: str, destination: str) -> pd.DataFrame:
    return frame.assign(Origin=origin, Dest=destination)


def read_airport_rows(
    store: Store, record: PartitionRecord
) -> dict[str, dict[str, object]]:
    table = pq.read_table(store.resolve(record.cleaned.relative_path))
    return {row["airport_code"]: row for row in table.to_pylist()}


def delete_file(path: Path) -> None:
    path.unlink()


def truncate_file(path: Path) -> None:
    path.write_bytes(b"damaged")


class TestCollectors:
    @pytest.fixture
    def downloader(self, airport_downloader: Downloader) -> RecordingDownloader:
        return RecordingDownloader(payload=airport_downloader.fetch("source"))

    @pytest.fixture
    def stored_codes(self, request: pytest.FixtureRequest) -> tuple[str, ...]:
        return request.param

    @pytest.fixture
    def stored_record(
        self,
        store: Store,
        airport_downloader: Downloader,
        stored_codes: tuple[str, ...],
    ) -> PartitionRecord:
        pair = prepare_airport_pair(airport_downloader.fetch("source"), stored_codes)
        return store.publish(
            Partition(dataset=Dataset.AIRPORTS),
            (pair,),
            provenance={"provider": "legacy"},
        )

    @pytest.fixture
    def outdated_record(
        self, store: Store, airport_downloader: Downloader
    ) -> PartitionRecord:
        payload = airport_downloader.fetch("source").replace(b"Atlanta", b"Outdated")
        pair = prepare_airport_pair(payload, ("ATL", "ORD"))
        return store.publish(
            Partition(dataset=Dataset.AIRPORTS),
            (pair,),
            provenance={"provider": "legacy"},
        )

    @pytest.fixture
    def outdated_rows(
        self, store: Store, outdated_record: PartitionRecord
    ) -> dict[str, dict[str, object]]:
        return read_airport_rows(store, outdated_record)

    @pytest.fixture
    def partial_downloader(self, airport_downloader: Downloader) -> RecordingDownloader:
        lines = airport_downloader.fetch("source").splitlines(keepends=True)
        listed = b"".join(line for line in lines if not line.startswith(b"JFK,"))
        return RecordingDownloader(payload=listed)

    @pytest.fixture(
        params=[
            pytest.param(delete_file, id="missing"),
            pytest.param(truncate_file, id="damaged"),
        ]
    )
    def damage(self, request: pytest.FixtureRequest) -> Callable[[Path], None]:
        return request.param

    @pytest.fixture(params=["raw", "cleaned"])
    def broken_partition(
        self,
        request: pytest.FixtureRequest,
        store: Store,
        shared_folder: SharedFolder,
        downloader: RecordingDownloader,
        damage: Callable[[Path], None],
    ) -> None:
        record = collect_airports(store, downloader, shared_folder.open)
        info = getattr(record, request.param)
        damage(store.resolve(info.relative_path))

    @pytest.mark.parametrize(
        "stored_codes",
        [
            pytest.param(("ATL", "JFK"), id="exact"),
            pytest.param(("ATL", "JFK", "ORD"), id="superset"),
        ],
        indirect=True,
    )
    def test_covering_rows_skip_download(
        self,
        store: Store,
        shared_folder: SharedFolder,
        stored_record: PartitionRecord,
        downloader: RecordingDownloader,
    ) -> None:
        record = collect_airports(store, downloader, shared_folder.open)
        assert read_airport_rows(store, record) == read_airport_rows(
            store, stored_record
        )
        assert downloader.urls == []

    @pytest.mark.parametrize("stored_codes", [("ATL", "JFK")], indirect=True)
    def test_force_downloads_despite_covering_rows(
        self,
        store: Store,
        shared_folder: SharedFolder,
        stored_record: PartitionRecord,
        downloader: RecordingDownloader,
    ) -> None:
        record = collect_airports(store, downloader, shared_folder.open, force=True)
        assert record.generation != stored_record.generation
        assert len(downloader.urls) == 1

    @pytest.mark.parametrize("stored_codes", [("ATL",)], indirect=True)
    @pytest.mark.usefixtures("stored_record")
    def test_uncovered_code_downloads_once(
        self, store: Store, shared_folder: SharedFolder, downloader: RecordingDownloader
    ) -> None:
        record = collect_airports(store, downloader, shared_folder.open)
        assert set(read_airport_rows(store, record)) == {"ATL", "JFK"}
        assert len(downloader.urls) == 1

    def test_unlisted_code_keeps_empty_row_and_warns(
        self,
        store: Store,
        shared_folder: SharedFolder,
        partial_downloader: RecordingDownloader,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        first = collect_airports(store, partial_downloader, shared_folder.open)
        second = collect_airports(store, partial_downloader, shared_folder.open)
        row = read_airport_rows(store, first)["JFK"]
        assert {name for name, value in row.items() if value is not None} == {
            "airport_code"
        }
        assert [
            entry.getMessage()
            for entry in caplog.records
            if entry.levelname == "WARNING"
        ] == ["Airport source does not list JFK"]
        assert second == first
        assert len(partial_downloader.urls) == 1

    @pytest.mark.usefixtures("broken_partition")
    def test_broken_partition_is_rebuilt(
        self, store: Store, shared_folder: SharedFolder, downloader: RecordingDownloader
    ) -> None:
        record = collect_airports(store, downloader, shared_folder.open)
        assert set(read_airport_rows(store, record)) == {"ATL", "JFK"}
        assert store.is_complete(Partition(dataset=Dataset.AIRPORTS))
        assert len(downloader.urls) == 2

    def test_new_codes_leave_stored_rows_unchanged(
        self,
        store: Store,
        shared_folder: SharedFolder,
        outdated_rows: dict[str, dict[str, object]],
        downloader: RecordingDownloader,
    ) -> None:
        record = collect_airports(store, downloader, shared_folder.open)
        rows = read_airport_rows(store, record)
        assert set(rows) == {"ATL", "JFK", "ORD"}
        assert {code: rows[code] for code in outdated_rows} == outdated_rows
        assert rows["JFK"]["airport_name"] == "New York"

    @pytest.mark.usefixtures("outdated_record")
    def test_force_replaces_stored_rows(
        self, store: Store, shared_folder: SharedFolder, downloader: RecordingDownloader
    ) -> None:
        record = collect_airports(store, downloader, shared_folder.open, force=True)
        rows = read_airport_rows(store, record)
        assert {code: row["airport_name"] for code, row in rows.items()} == {
            "ATL": "Atlanta",
            "JFK": "New York",
        }

    @pytest.mark.usefixtures("outdated_record")
    def test_added_codes_keep_prior_provenance(
        self, store: Store, shared_folder: SharedFolder, downloader: RecordingDownloader
    ) -> None:
        record = collect_airports(store, downloader, shared_folder.open)
        assert json.loads(record.provenance_json) == {
            "provider": "OurAirports",
            "url": downloader.urls[0],
            "source_sha256": hashlib.sha256(downloader.payload).hexdigest(),
            "airport_codes": ["JFK"],
            "shared_months": {"2023-01": hash_month(shared_folder, 1)},
            "prior": {"provider": "legacy"},
        }

    @pytest.mark.usefixtures("outdated_record")
    def test_added_codes_count_matches_files(
        self, store: Store, shared_folder: SharedFolder, downloader: RecordingDownloader
    ) -> None:
        record = collect_airports(store, downloader, shared_folder.open)
        assert [
            pq.read_metadata(store.resolve(info.relative_path)).num_rows
            for info in (record.raw, record.cleaned)
        ] == [record.rows, record.rows]
        assert record.rows == 3


class TestSharedMonths:
    @pytest.fixture
    def downloader(self, airport_downloader: Downloader) -> RecordingDownloader:
        added = b"".join(
            f"{code},K{code},{code},large_airport,41.9,-87.9,672,US,US-IL,{code},yes\n".encode()
            for code in ("ORD", "DEN", "SEA")
        )
        return RecordingDownloader(payload=airport_downloader.fetch("source") + added)

    @pytest.fixture
    def recording(self, shared_folder: SharedFolder) -> RecordingFolder:
        return RecordingFolder(folder=shared_folder)

    @pytest.fixture
    def published_months(
        self, shared_folder: SharedFolder, marketing_frame: pd.DataFrame
    ) -> None:
        shared_folder.publish(route_frame(marketing_frame, "ORD", "ATL"), month=2)
        shared_folder.publish(
            route_frame(marketing_frame, "SEA", "SEA"), year=2022, month=12
        )

    @pytest.fixture
    def collected(
        self,
        store: Store,
        downloader: RecordingDownloader,
        recording: RecordingFolder,
        published_months: None,
    ) -> PartitionRecord:
        record = collect_airports(store, downloader, recording.open)
        recording.files.fetched.clear()
        downloader.urls.clear()
        return record

    @pytest.fixture(params=[pytest.param(2, id="changed"), pytest.param(3, id="new")])
    def republished_month(
        self,
        request: pytest.FixtureRequest,
        collected: PartitionRecord,
        shared_folder: SharedFolder,
        marketing_frame: pd.DataFrame,
    ) -> int:
        frame = route_frame(marketing_frame, "DEN", "ORD")
        shared_folder.publish(frame, month=request.param)
        return request.param

    @pytest.fixture
    def legacy_record(
        self, store: Store, airport_downloader: Downloader
    ) -> PartitionRecord:
        pair = prepare_airport_pair(airport_downloader.fetch("source"), ("ATL",))
        return store.publish(
            Partition(dataset=Dataset.AIRPORTS),
            (pair,),
            provenance={"flight_generations": {"2023/01": "old"}},
        )

    @pytest.fixture
    def unpublished_folder(self, tmp_path: Path) -> SharedFolder:
        folder = SharedFolder(root=tmp_path.joinpath("unpublished"))
        Path(folder.options.months_path).mkdir(parents=True)
        return folder

    @pytest.mark.usefixtures("published_months")
    def test_collects_airports_of_months_from_first_year(
        self,
        store: Store,
        downloader: RecordingDownloader,
        recording: RecordingFolder,
    ) -> None:
        record = collect_airports(store, downloader, recording.open)
        assert set(read_airport_rows(store, record)) == {"ATL", "JFK", "ORD"}
        assert recording.files.data_months == [
            "year=2023/month=01",
            "year=2023/month=02",
        ]

    def test_unchanged_months_download_no_data(
        self,
        store: Store,
        downloader: RecordingDownloader,
        recording: RecordingFolder,
        collected: PartitionRecord,
    ) -> None:
        record = collect_airports(store, downloader, recording.open)
        assert record == collected
        assert recording.files.data_months == []
        assert downloader.urls == []

    def test_reads_only_the_republished_month(
        self,
        store: Store,
        downloader: RecordingDownloader,
        recording: RecordingFolder,
        republished_month: int,
    ) -> None:
        record = collect_airports(store, downloader, recording.open)
        assert recording.files.data_months == [
            f"year=2023/month={republished_month:02d}"
        ]
        assert set(read_airport_rows(store, record)) == {"ATL", "DEN", "JFK", "ORD"}
        assert json.loads(record.provenance_json)["airport_codes"] == ["DEN"]

    @pytest.mark.usefixtures("legacy_record")
    def test_extends_airports_recorded_from_local_flights(
        self,
        store: Store,
        downloader: RecordingDownloader,
        shared_folder: SharedFolder,
    ) -> None:
        record = collect_airports(store, downloader, shared_folder.open)
        provenance = json.loads(record.provenance_json)
        assert set(read_airport_rows(store, record)) == {"ATL", "JFK"}
        assert provenance["airport_codes"] == ["JFK"]
        assert list(provenance["shared_months"]) == ["2023-01"]

    def test_no_published_month_publishes_nothing(
        self,
        store: Store,
        downloader: RecordingDownloader,
        unpublished_folder: SharedFolder,
    ) -> None:
        with pytest.raises(MissingDatasetError):
            collect_airports(store, downloader, unpublished_folder.open)
        assert store.manifest.get(Partition(dataset=Dataset.AIRPORTS)) is None
        assert downloader.urls == []
