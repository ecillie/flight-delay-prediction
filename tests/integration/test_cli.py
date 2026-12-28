from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import databricks.sdk
import pytest
import requests
from conftest import FakeStateClient, SharedFolder, read_report

from flightdelay.cli import main
from flightdelay.ingestion.airports.services import collect_airports
from flightdelay.ingestion.common.domain import Downloader
from flightdelay.storage.domain import Dataset, Partition
from flightdelay.storage.store import Store

FLIGHTS = Partition(dataset=Dataset.FLIGHTS, year=2023, month=1)
AIRPORTS = Partition(dataset=Dataset.AIRPORTS)
WEATHER_YEAR = Partition(dataset=Dataset.WEATHER_YEAR, year=2023)


@dataclass(slots=True, kw_only=True, frozen=True)
class FakeResponse:
    content: bytes

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None


@dataclass(slots=True, kw_only=True, frozen=True)
class FakeWeb:
    airports: bytes
    weather: bytes
    requested: list[str] = field(default_factory=list)

    def get(self, url: str, **options: object) -> FakeResponse:
        self.requested.append(url)
        if url.endswith("airports.csv"):
            return FakeResponse(content=self.airports)
        return FakeResponse(content=self.weather)


@dataclass(slots=True, kw_only=True, frozen=True)
class Outcome:
    code: int
    printed: Mapping[str, object]


@dataclass(slots=True, kw_only=True, frozen=True)
class CommandLine:
    root: Path
    capsys: pytest.CaptureFixture[str]

    def run(self, command: str, *options: str) -> Outcome:
        code = main([command, "--root", str(self.root), *options])
        return Outcome(code=code, printed=read_report(self.capsys))


def summarize_stored(store: Store, partition: Partition, rows: int) -> Outcome:
    record = store.manifest.get(partition)
    assert record is not None
    return Outcome(
        code=0,
        printed={
            "dataset": partition.dataset,
            "partition": partition.key,
            "generation": record.generation,
            "rows": rows,
            "status": "complete",
        },
    )


@pytest.fixture(autouse=True)
def web(
    monkeypatch: pytest.MonkeyPatch,
    airport_downloader: Downloader,
    weather_downloader: Downloader,
) -> FakeWeb:
    fake = FakeWeb(
        airports=airport_downloader.fetch("source"),
        weather=weather_downloader.fetch("source"),
    )
    monkeypatch.setattr(requests.Session, "get", fake.get)
    return fake


@pytest.fixture
def command_line(store: Store, capsys: pytest.CaptureFixture[str]) -> CommandLine:
    return CommandLine(root=store.options.root, capsys=capsys)


@pytest.fixture
def stored_airports(
    published_flights: Store,
    airport_downloader: Downloader,
    shared_folder: SharedFolder,
) -> Store:
    collect_airports(published_flights, airport_downloader, shared_folder.open)
    return published_flights


@dataclass(slots=True, kw_only=True, frozen=True)
class FakeWorkspace:
    files: FakeStateClient = field(default_factory=FakeStateClient)

    def connect(self) -> Self:
        return self


class TestCollectFlights:
    ARGUMENTS = ("collect-flights", "--year", "2023", "--month", "1")

    @pytest.fixture
    def arguments(self, shared_folder: SharedFolder) -> tuple[str, ...]:
        return (*self.ARGUMENTS, "--shared-root", str(shared_folder.root))

    def test_prints_the_collected_partition(
        self,
        store: Store,
        command_line: CommandLine,
        web: FakeWeb,
        arguments: tuple[str, ...],
    ) -> None:
        outcome = command_line.run(*arguments)
        assert outcome == summarize_stored(store, FLIGHTS, 3)
        assert web.requested == []

    def test_reads_again_only_when_forced(
        self, command_line: CommandLine, arguments: tuple[str, ...]
    ) -> None:
        first = command_line.run(*arguments)
        assert command_line.run(*arguments) == first
        forced = command_line.run(*arguments, "--force")
        assert forced.printed["generation"] != first.printed["generation"]

    @pytest.fixture
    def volume(
        self, monkeypatch: pytest.MonkeyPatch, shared_folder: SharedFolder
    ) -> FakeWorkspace:
        workspace = FakeWorkspace()
        shared_folder.copy_to_volume(workspace.files)
        monkeypatch.setattr(databricks.sdk, "WorkspaceClient", workspace.connect)
        return workspace

    @pytest.mark.usefixtures("volume")
    def test_reads_the_volume_without_a_folder(
        self, store: Store, command_line: CommandLine, web: FakeWeb
    ) -> None:
        outcome = command_line.run(*self.ARGUMENTS)
        assert outcome == summarize_stored(store, FLIGHTS, 3)
        assert web.requested == []


class TestCollectAirports:
    @pytest.fixture
    def arguments(self, shared_folder: SharedFolder) -> tuple[str, ...]:
        return ("collect-airports", "--shared-root", str(shared_folder.root))

    def test_prints_the_collected_reference(
        self, store: Store, command_line: CommandLine, arguments: tuple[str, ...]
    ) -> None:
        outcome = command_line.run(*arguments)
        assert outcome == summarize_stored(store, AIRPORTS, 2)

    def test_downloads_again_only_when_forced(
        self,
        stored_airports: Store,
        command_line: CommandLine,
        web: FakeWeb,
        arguments: tuple[str, ...],
    ) -> None:
        repeated = command_line.run(*arguments)
        assert repeated == summarize_stored(stored_airports, AIRPORTS, 2)
        assert web.requested == []
        forced = command_line.run(*arguments, "--force")
        assert forced.printed["generation"] != repeated.printed["generation"]
        assert len(web.requested) == 1


@pytest.mark.usefixtures("stored_airports")
class TestCollectWeather:
    @pytest.mark.parametrize(
        ("options", "partitions"),
        [
            pytest.param([], 2, id="every-airport"),
            pytest.param(["--airport", "ATL"], 1, id="one-airport"),
        ],
    )
    def test_prints_the_collected_totals(
        self,
        command_line: CommandLine,
        web: FakeWeb,
        options: list[str],
        partitions: int,
    ) -> None:
        outcome = command_line.run("collect-weather", "--year", "2023", *options)
        printed = {"complete_partitions": partitions, "rows": 8760 * partitions}
        assert outcome == Outcome(code=0, printed=printed)
        assert len(web.requested) == partitions

    def test_downloads_again_only_when_forced(
        self, command_line: CommandLine, web: FakeWeb
    ) -> None:
        arguments = ("collect-weather", "--year", "2023", "--airport", "ATL")
        first = command_line.run(*arguments)
        web.requested.clear()
        assert command_line.run(*arguments) == first
        assert web.requested == []
        assert command_line.run(*arguments, "--force") == first
        assert len(web.requested) == 1


class TestCompactWeather:
    def test_prints_the_compacted_year(
        self, published_weather: Store, command_line: CommandLine, web: FakeWeb
    ) -> None:
        outcome = command_line.run("compact-weather", "--year", "2023")
        assert outcome == summarize_stored(published_weather, WEATHER_YEAR, 8760)
        assert web.requested == []

    @pytest.mark.usefixtures("published_weather")
    def test_compacts_again_only_when_forced(self, command_line: CommandLine) -> None:
        arguments = ("compact-weather", "--year", "2023")
        first = command_line.run(*arguments)
        assert command_line.run(*arguments) == first
        forced = command_line.run(*arguments, "--force")
        assert forced.printed["generation"] != first.printed["generation"]


class TestAudit:
    def test_prints_the_store_summary(
        self, published_flights: Store, command_line: CommandLine, web: FakeWeb
    ) -> None:
        outcome = command_line.run("audit")
        printed = {
            "complete_partitions": 1,
            "unreferenced_files": [],
            "staging_entries": [],
        }
        assert outcome == Outcome(code=0, printed=printed)
        assert web.requested == []


class TestUsageErrors:
    @pytest.mark.parametrize(
        "arguments",
        [
            pytest.param(["collect-flights", "--month", "1"], id="flights-no-year"),
            pytest.param(["collect-flights", "--year", "2023"], id="flights-no-month"),
            pytest.param(
                [
                    "collect-flights",
                    "--year",
                    "2023",
                    "--month",
                    "1",
                    "--airport",
                    "ATL",
                ],
                id="flights-airport",
            ),
            pytest.param(["collect-airports", "--year", "2023"], id="airports-year"),
            pytest.param(["collect-weather"], id="weather-no-year"),
            pytest.param(
                ["collect-weather", "--year", "2023", "--month", "1"],
                id="weather-month",
            ),
            pytest.param(["compact-weather"], id="compact-no-year"),
            pytest.param(
                ["compact-weather", "--year", "2023", "--airport", "ATL"],
                id="compact-airport",
            ),
            pytest.param(["audit", "--year", "2023"], id="audit-year"),
        ],
    )
    def test_refuses_the_command(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        web: FakeWeb,
        arguments: list[str],
    ) -> None:
        root = tmp_path.joinpath("untouched")
        command, *options = arguments
        with pytest.raises(SystemExit) as exit_info:
            main([command, "--root", str(root), *options])
        assert exit_info.value.code == 2
        output = capsys.readouterr()
        assert output.out == ""
        assert "error: " in output.err
        assert web.requested == []
        assert not root.exists()
