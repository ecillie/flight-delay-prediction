import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Self

import pytest
import requests

from flightdelay.cli import build_parser, main
from flightdelay.ingestion import run_all
from flightdelay.ingestion.common.domain import Downloader
from flightdelay.ingestion.run_all import CommandOptions, Source

LABELS = (
    "flights/2023-01",
    "airports/current",
    "weather/2023/ATL",
    "weather/2023/JFK",
    "weather_year/2023",
)
JANUARY_ARGUMENTS = ("--from", "2023-01", "--until", "2023-01")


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
    flights: Downloader
    airports: bytes
    weather: bytes
    requested: list[str] = field(default_factory=list)

    def get(self, url: str, **options: object) -> FakeResponse:
        self.requested.append(url)
        if url.endswith(".zip"):
            return FakeResponse(content=self.flights.fetch(url))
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

    def run(
        self,
        entry: Callable[[Sequence[str]], int],
        prefix: Sequence[str],
        options: Sequence[str],
    ) -> Outcome:
        code = entry([*prefix, "--root", str(self.root), *options])
        return Outcome(code=code, printed=json.loads(self.capsys.readouterr().out))

    def ingest(self, *options: str) -> Outcome:
        return self.run(main, ["ingest"], [*JANUARY_ARGUMENTS, *options])

    def run_module(self, *options: str) -> Outcome:
        return self.run(run_all.main, [], [*JANUARY_ARGUMENTS, *options])


def report_collected(*labels: str) -> Outcome:
    return Outcome(code=0, printed=report_body(collected=labels))


def report_complete(*labels: str) -> Outcome:
    return Outcome(code=0, printed=report_body(already_complete=labels))


def report_body(
    collected: Sequence[str] = (), already_complete: Sequence[str] = ()
) -> dict[str, object]:
    return {
        "collected": list(collected),
        "already_complete": list(already_complete),
        "not_published": [],
        "skipped": [],
        "failed": [],
    }


@pytest.fixture(autouse=True)
def web(
    monkeypatch: pytest.MonkeyPatch,
    bts_downloader: Downloader,
    airport_downloader: Downloader,
    weather_downloader: Downloader,
) -> FakeWeb:
    fake = FakeWeb(
        flights=bts_downloader,
        airports=airport_downloader.fetch("source"),
        weather=weather_downloader.fetch("source"),
    )
    monkeypatch.setattr(requests.Session, "get", fake.get)
    return fake


@pytest.fixture
def command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> CommandLine:
    return CommandLine(root=tmp_path.joinpath("lake"), capsys=capsys)


@pytest.fixture
def module_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> CommandLine:
    return CommandLine(root=tmp_path.joinpath("module"), capsys=capsys)


@pytest.fixture
def complete_lake(command_line: CommandLine, web: FakeWeb) -> CommandLine:
    command_line.ingest()
    web.requested.clear()
    return command_line


class TestIngest:
    def test_prints_the_same_report_as_the_module(
        self, command_line: CommandLine, module_line: CommandLine
    ) -> None:
        outcome = command_line.ingest()
        assert outcome == report_collected(*LABELS)
        assert outcome == module_line.run_module()

    def test_second_run_downloads_nothing(
        self, complete_lake: CommandLine, web: FakeWeb
    ) -> None:
        assert complete_lake.ingest() == report_complete(*LABELS)
        assert web.requested == []

    @pytest.mark.parametrize(
        ("source", "labels"),
        [
            pytest.param(Source.FLIGHTS, LABELS[:1], id="flights"),
            pytest.param(Source.AIRPORTS, LABELS[1:2], id="airports"),
            pytest.param(Source.WEATHER, LABELS[2:], id="weather"),
        ],
    )
    def test_source_limits_the_run(
        self, complete_lake: CommandLine, source: Source, labels: tuple[str, ...]
    ) -> None:
        outcome = complete_lake.ingest("--source", source)
        assert outcome == report_complete(*labels)

    def test_exits_with_failure_when_a_source_fails(
        self, command_line: CommandLine
    ) -> None:
        outcome = command_line.ingest("--source", "weather")
        failed = outcome.printed["failed"]
        assert outcome.code == 1
        assert isinstance(failed, list)
        assert [failure["label"] for failure in failed] == ["weather"]


class TestEntryPointOptions:
    @pytest.mark.parametrize(
        "arguments",
        [
            pytest.param([], id="defaults"),
            pytest.param(["--source", "weather"], id="source"),
            pytest.param(["--from", "2023-01"], id="from"),
            pytest.param(["--until", "2023-01"], id="until"),
            pytest.param(["--root", "elsewhere"], id="root"),
        ],
    )
    def test_both_parse_the_same_options(self, arguments: list[str]) -> None:
        parsed = vars(build_parser().parse_args(["ingest", *arguments]))
        module = vars(run_all.build_parser().parse_args(arguments))
        assert parsed.pop("command") == "ingest"
        assert parsed == module
        assert set(parsed) == set(asdict(CommandOptions()))

    @pytest.mark.parametrize(
        ("entry", "prefix"),
        [
            pytest.param(main, ["ingest"], id="cli"),
            pytest.param(run_all.main, [], id="module"),
        ],
    )
    def test_neither_offers_force(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        entry: Callable[[Sequence[str]], int],
        prefix: list[str],
    ) -> None:
        root = tmp_path.joinpath("untouched")
        with pytest.raises(SystemExit) as exit_info:
            entry([*prefix, "--root", str(root), "--force"])
        assert exit_info.value.code == 2
        assert "unrecognized arguments: --force" in capsys.readouterr().err
        assert not root.exists()


class TestUsageErrors:
    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            pytest.param(["--from", "2023-13"], "Invalid month", id="malformed"),
            pytest.param(
                ["--from", "2023-02", "--until", "2023-01"],
                "is after end month",
                id="reversed",
            ),
        ],
    )
    def test_refuses_a_bad_date_range(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        web: FakeWeb,
        arguments: list[str],
        message: str,
    ) -> None:
        root = tmp_path.joinpath("untouched")
        with pytest.raises(SystemExit) as exit_info:
            main(["ingest", "--root", str(root), *arguments])
        assert exit_info.value.code == 2
        output = capsys.readouterr()
        assert output.out == ""
        assert message in output.err
        assert web.requested == []
        assert not root.exists()
