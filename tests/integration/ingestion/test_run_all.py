import json
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path

import pytest
import requests
from conftest import SharedFolder, read_report, refuse_shared_source

from flightdelay.ingestion.common.domain import Downloader, RequestParams
from flightdelay.ingestion.common.run import RunRange, RunReport, create_run_range
from flightdelay.ingestion.run_all import (
    Collection,
    CollectionOptions,
    Source,
    main,
)
from flightdelay.storage.store import Store

LABELS = (
    "flights/2023-01",
    "airports/current",
    "weather/2023/ATL",
    "weather/2023/JFK",
    "weather_year/2023",
)
REQUEST_ORDER = [
    Source.AIRPORTS,
    Source.WEATHER,
    Source.WEATHER,
]
JANUARY_ARGUMENTS = ["--from", "2023-01", "--until", "2023-01"]


@dataclass(slots=True, kw_only=True, frozen=True)
class SourceDownloader:
    payloads: dict[Source, bytes]
    requested: list[Source] = field(default_factory=list)

    def fetch(self, url: str, params: RequestParams | None = None) -> bytes:
        source = find_source(url)
        self.requested.append(source)
        return self.payloads[source]


def find_source(url: str) -> Source:
    if url.endswith("airports.csv"):
        return Source.AIRPORTS
    return Source.WEATHER


def refuse_request(*arguments: object, **options: object) -> None:
    raise requests.ConnectionError("tests make no network calls")


@pytest.fixture
def downloader(
    airport_downloader: Downloader,
    weather_downloader: Downloader,
) -> SourceDownloader:
    return SourceDownloader(
        payloads={
            Source.AIRPORTS: airport_downloader.fetch("source"),
            Source.WEATHER: weather_downloader.fetch("source"),
        },
    )


@pytest.fixture
def january() -> RunRange:
    return create_run_range("2023-01", "2023-01", date(2026, 12, 23))


@pytest.fixture
def options(january: RunRange) -> CollectionOptions:
    return CollectionOptions(run_range=january)


@pytest.fixture
def complete_store(
    store: Store,
    downloader: SourceDownloader,
    shared_folder: SharedFolder,
    options: CollectionOptions,
) -> Store:
    Collection(store=store, downloader=downloader, open_source=shared_folder.open).run(
        options
    )
    downloader.requested.clear()
    return store


class TestCollection:
    def test_collects_sources_in_order(
        self,
        store: Store,
        downloader: SourceDownloader,
        shared_folder: SharedFolder,
        options: CollectionOptions,
    ) -> None:
        report = Collection(
            store=store, downloader=downloader, open_source=shared_folder.open
        ).run(options)
        assert report == RunReport(collected=LABELS)
        assert downloader.requested == REQUEST_ORDER

    def test_second_run_downloads_nothing(
        self,
        complete_store: Store,
        downloader: SourceDownloader,
        shared_folder: SharedFolder,
        options: CollectionOptions,
    ) -> None:
        collection = Collection(
            store=complete_store,
            downloader=downloader,
            open_source=shared_folder.open,
        )
        report = collection.run(options)
        assert report == RunReport(already_complete=LABELS)
        assert downloader.requested == []

    @pytest.mark.parametrize(
        ("source", "labels"),
        [
            pytest.param(Source.FLIGHTS, LABELS[:1], id="flights"),
            pytest.param(Source.AIRPORTS, LABELS[1:2], id="airports"),
            pytest.param(Source.WEATHER, LABELS[2:], id="weather"),
        ],
    )
    def test_chosen_source_runs_alone(
        self,
        complete_store: Store,
        downloader: SourceDownloader,
        shared_folder: SharedFolder,
        options: CollectionOptions,
        source: Source,
        labels: tuple[str, ...],
    ) -> None:
        opener = (
            shared_folder.open if source == Source.AIRPORTS else refuse_shared_source
        )
        collection = Collection(
            store=complete_store, downloader=downloader, open_source=opener
        )
        report = collection.run(replace(options, sources=(source,)))
        assert report == RunReport(already_complete=labels)

    def test_skipped_source_is_reported_without_opening_the_shared_files(
        self,
        store: Store,
        downloader: SourceDownloader,
        options: CollectionOptions,
    ) -> None:
        collection = Collection(
            store=store, downloader=downloader, open_source=refuse_shared_source
        )
        report = collection.run(
            replace(options, sources=(Source.FLIGHTS,), skipped=(Source.FLIGHTS,))
        )
        assert report == RunReport(skipped=("flights",))
        assert store.manifest.records() == ()

    @pytest.fixture
    def damaged_airports(self, downloader: SourceDownloader) -> SourceDownloader:
        payloads = downloader.payloads | {Source.AIRPORTS: b"not,airports\n1,2\n"}
        return replace(downloader, payloads=payloads)

    def test_failed_source_is_reported_and_later_sources_run(
        self,
        store: Store,
        damaged_airports: SourceDownloader,
        shared_folder: SharedFolder,
        options: CollectionOptions,
    ) -> None:
        collection = Collection(
            store=store, downloader=damaged_airports, open_source=shared_folder.open
        )
        report = collection.run(options)
        assert report.collected == ("flights/2023-01",)
        assert [failure.label for failure in report.failed] == [
            "airports/current",
            "weather",
        ]
        assert report.failed[1].reason.startswith("MissingDatasetError")

    @pytest.fixture
    def unpublished_folder(self, tmp_path: Path) -> SharedFolder:
        folder = SharedFolder(root=tmp_path.joinpath("unpublished"))
        Path(folder.options.months_path).mkdir(parents=True)
        return folder

    @pytest.mark.parametrize(
        ("source", "label"),
        [
            pytest.param(Source.AIRPORTS, "airports/current", id="no-months"),
            pytest.param(Source.WEATHER, "weather", id="no-airports"),
        ],
    )
    def test_missing_input_is_reported_as_failed(
        self,
        store: Store,
        downloader: SourceDownloader,
        unpublished_folder: SharedFolder,
        options: CollectionOptions,
        source: Source,
        label: str,
    ) -> None:
        collection = Collection(
            store=store, downloader=downloader, open_source=unpublished_folder.open
        )
        report = collection.run(replace(options, sources=(source,)))
        assert [failure.label for failure in report.failed] == [label]
        assert report.failed[0].reason.startswith("MissingDatasetError")
        assert downloader.requested == []


class TestCurrentYear:
    @pytest.fixture
    def january_downloader(
        self, downloader: SourceDownloader, weather_body: dict[str, object]
    ) -> SourceDownloader:
        hourly = weather_body["hourly"]
        assert isinstance(hourly, dict)
        january_hours = {name: column[:744] for name, column in hourly.items()}
        payload = json.dumps(weather_body | {"hourly": january_hours}).encode()
        return replace(
            downloader, payloads=downloader.payloads | {Source.WEATHER: payload}
        )

    @pytest.fixture
    def current_options(self) -> CollectionOptions:
        run_range = create_run_range("2023-01", "2023-01", date(2023, 3, 15))
        return CollectionOptions(run_range=run_range)

    def test_collects_current_year_once(
        self,
        store: Store,
        january_downloader: SourceDownloader,
        shared_folder: SharedFolder,
        current_options: CollectionOptions,
    ) -> None:
        collection = Collection(
            store=store,
            downloader=january_downloader,
            open_source=shared_folder.open,
        )
        first = collection.run(current_options)
        january_downloader.requested.clear()
        second = collection.run(current_options)
        assert first == RunReport(collected=LABELS)
        assert second == RunReport(already_complete=LABELS)
        assert january_downloader.requested == []

    def test_missing_shared_folder_fails_weather(
        self,
        complete_store: Store,
        downloader: SourceDownloader,
        current_options: CollectionOptions,
        tmp_path: Path,
    ) -> None:
        collection = Collection(
            store=complete_store,
            downloader=downloader,
            open_source=SharedFolder(root=tmp_path.joinpath("absent")).open,
        )
        report = collection.run(replace(current_options, sources=(Source.WEATHER,)))
        assert report.skipped == ()
        assert [failure.label for failure in report.failed] == ["weather"]
        assert report.failed[0].reason.startswith("SharedFilesMissingError")
        assert downloader.requested == []


class TestMain:
    @pytest.fixture(autouse=True)
    def offline(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(requests.Session, "get", refuse_request)

    def test_prints_report_and_succeeds(
        self,
        complete_store: Store,
        shared_folder: SharedFolder,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        root = str(complete_store.options.root)
        shared = str(shared_folder.root)
        code = main(["--root", root, "--shared-root", shared, *JANUARY_ARGUMENTS])
        assert code == 0
        assert read_report(capsys) == {
            "collected": [],
            "already_complete": list(LABELS),
            "not_published": [],
            "skipped": [],
            "failed": [],
            "databricks": {
                "upload": {
                    "status": "skipped",
                    "reason": (
                        "neither DATABRICKS_HOST nor DATABRICKS_CONFIG_PROFILE is set"
                    ),
                    "uploaded": None,
                    "deleted": None,
                    "already_present": None,
                },
                "job": {
                    "status": "skipped",
                    "reason": "DATABRICKS_PIPELINE_JOB_ID is not set",
                    "run_id": None,
                    "url": None,
                },
            },
        }

    def test_exits_with_failure_when_a_source_fails(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        root = str(tmp_path.joinpath("empty"))
        code = main(["--root", root, "--source", "weather", *JANUARY_ARGUMENTS])
        assert code == 1
        failed = read_report(capsys)["failed"]
        assert isinstance(failed, list)
        assert [failure["label"] for failure in failed] == ["weather"]

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            pytest.param(["--from", "2023-13"], "Invalid month", id="malformed"),
            pytest.param(
                ["--from", "2023-02", "--until", "2023-01"],
                "is after end month",
                id="reversed",
            ),
            pytest.param(["--source", "tides"], "invalid Source value", id="source"),
            pytest.param(["--force"], "unrecognized arguments", id="force"),
        ],
    )
    def test_refuses_bad_usage(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        arguments: list[str],
        message: str,
    ) -> None:
        root = tmp_path.joinpath("untouched")
        with pytest.raises(SystemExit) as exit_info:
            main(["--root", str(root), *arguments])
        assert exit_info.value.code == 2
        assert message in capsys.readouterr().err
        assert not root.exists()
