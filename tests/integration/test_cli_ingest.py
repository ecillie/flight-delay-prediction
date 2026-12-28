import json
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Self

import databricks.sdk
import pytest
import requests
from conftest import SharedFolder, read_report
from databricks.sdk.errors import NotFound, PermissionDenied
from databricks.sdk.service.files import DirectoryEntry
from databricks.sdk.service.jobs import (
    Job,
    JobSettings,
    NotebookTask,
    QueueSettings,
    Run,
    RunNowResponse,
    Task,
    TaskDependency,
    Wait,
)

from flightdelay.cli import build_parser, main
from flightdelay.databricks.state import StateOptions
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
HOST = "https://secret-workspace.invalid"
JOB_ID = 77
RUN_ID = 901
RUN_URL = f"{HOST}/jobs/77/runs/901"
NOTEBOOKS = (
    "01_bronze_raw_data_ingestion",
    "02_silver_transformations",
    "03_gold_feature_engineering",
)
STORE_FILES = 2
FIRST_STATE = f"{StateOptions().manifests_path}/00000001.json"
EMPTY_STATE = b'{"schema_version": 1, "records": []}'
UPLOAD_OFF = "neither DATABRICKS_HOST nor DATABRICKS_CONFIG_PROFILE is set"
NO_JOB_ID = "DATABRICKS_PIPELINE_JOB_ID is not set"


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
    shared: Path
    capsys: pytest.CaptureFixture[str]

    def run(
        self,
        entry: Callable[[Sequence[str]], int],
        prefix: Sequence[str],
        options: Sequence[str],
    ) -> Outcome:
        shared = ["--shared-root", str(self.shared)]
        code = entry([*prefix, "--root", str(self.root), *shared, *options])
        return Outcome(code=code, printed=read_report(self.capsys))

    def ingest(self, *options: str) -> Outcome:
        return self.run(main, ["ingest"], [*JANUARY_ARGUMENTS, *options])

    def run_module(self, *options: str) -> Outcome:
        return self.run(run_all.main, [], [*JANUARY_ARGUMENTS, *options])


def seed_sizes() -> dict[str, int]:
    return {FIRST_STATE: len(EMPTY_STATE)}


def seed_contents() -> dict[str, bytes]:
    return {FIRST_STATE: EMPTY_STATE}


@dataclass(slots=True, kw_only=True)
class FakeFiles:
    sizes: dict[str, int] = field(default_factory=seed_sizes)
    contents: dict[str, bytes] = field(default_factory=seed_contents)
    upload_error: Exception | None = None

    @property
    def raw_paths(self) -> list[str]:
        state = f"{StateOptions().root}/"
        return [path for path in self.sizes if not path.startswith(state)]

    def download_to(self, file_path: str, destination: str) -> None:
        Path(destination).write_bytes(self.contents[file_path])

    def list_directory_contents(self, directory_path: str) -> Iterator[DirectoryEntry]:
        prefix = f"{directory_path}/"
        inside = [path for path in self.sizes if path.startswith(prefix)]
        if not inside:
            raise NotFound("no directory")
        names = {path.removeprefix(prefix).partition("/")[0] for path in inside}
        for child in (f"{prefix}{name}" for name in sorted(names)):
            yield DirectoryEntry(
                path=child,
                is_directory=child not in self.sizes,
                file_size=self.sizes.get(child),
            )

    def create_directory(self, directory_path: str) -> None:
        return None

    def upload_from(
        self, file_path: str, source_path: str, *, overwrite: bool | None = None
    ) -> None:
        logging.getLogger("databricks.sdk").warning("slow call to %s", HOST)
        logging.getLogger("databricks.sdk.mixins.files").warning("retry %s", HOST)
        if self.upload_error is not None:
            raise self.upload_error
        self.contents[file_path] = Path(source_path).read_bytes()
        self.sizes[file_path] = len(self.contents[file_path])

    def delete(self, file_path: str) -> None:
        del self.sizes[file_path]


@dataclass(slots=True, kw_only=True)
class FakeJobs:
    notebooks: tuple[str, ...] = NOTEBOOKS
    run_error: Exception | None = None
    started: list[int] = field(default_factory=list)

    def get(self, job_id: int) -> Job:
        tasks = [
            Task(
                task_key=name,
                notebook_task=NotebookTask(notebook_path=f"/Workspace/{name}"),
                depends_on=[
                    TaskDependency(task_key=parent)
                    for parent in self.notebooks[:position][-1:]
                ],
            )
            for position, name in enumerate(self.notebooks)
        ]
        return Job(job_id=job_id, settings=JobSettings(tasks=tasks))

    def run_now(self, job_id: int, *, queue: QueueSettings | None = None) -> Wait[Run]:
        if self.run_error is not None:
            raise self.run_error
        self.started.append(job_id)
        return Wait(Run, response=RunNowResponse(run_id=RUN_ID), run_id=RUN_ID)

    def get_run(self, run_id: int) -> Run:
        return Run(run_id=run_id, run_page_url=RUN_URL)


@dataclass(slots=True, kw_only=True, frozen=True)
class FakeWorkspace:
    files: FakeFiles = field(default_factory=FakeFiles)
    jobs: FakeJobs = field(default_factory=FakeJobs)
    login_error: Exception | None = None

    def connect(self) -> FakeWorkspace:
        if self.login_error is not None:
            raise self.login_error
        return self


def upload_part(
    status: str,
    reason: str | None = None,
    uploaded: int | None = None,
    deleted: int | None = None,
    already_present: int | None = None,
) -> dict[str, object]:
    return {
        "status": status,
        "reason": reason,
        "uploaded": uploaded,
        "deleted": deleted,
        "already_present": already_present,
    }


def job_part(
    status: str,
    reason: str | None = None,
    run_id: int | None = None,
    url: str | None = None,
) -> dict[str, object]:
    return {"status": status, "reason": reason, "run_id": run_id, "url": url}


STARTED = job_part("done", run_id=RUN_ID, url=RUN_URL)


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
        "databricks": {
            "upload": upload_part("skipped", UPLOAD_OFF),
            "job": job_part("skipped", NO_JOB_ID),
        },
    }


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
def command_line(
    tmp_path: Path, shared_folder: SharedFolder, capsys: pytest.CaptureFixture[str]
) -> CommandLine:
    return CommandLine(
        root=tmp_path.joinpath("lake"), shared=shared_folder.root, capsys=capsys
    )


@pytest.fixture
def module_line(
    tmp_path: Path, shared_folder: SharedFolder, capsys: pytest.CaptureFixture[str]
) -> CommandLine:
    return CommandLine(
        root=tmp_path.joinpath("module"), shared=shared_folder.root, capsys=capsys
    )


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

    def test_complete_run_needs_no_databricks_client(
        self, complete_lake: CommandLine, capsys: pytest.CaptureFixture[str]
    ) -> None:
        root = str(complete_lake.root)
        shared = str(complete_lake.shared)
        code = main(
            ["ingest", "--root", root, "--shared-root", shared, *JANUARY_ARGUMENTS]
        )
        assert code == 0
        assert read_report(capsys) == report_complete(*LABELS).printed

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


class TestDatabricksSteps:
    @pytest.fixture
    def workspace(self, monkeypatch: pytest.MonkeyPatch) -> FakeWorkspace:
        fake = FakeWorkspace()
        monkeypatch.setenv("DATABRICKS_HOST", HOST)
        monkeypatch.setenv("DATABRICKS_PIPELINE_JOB_ID", str(JOB_ID))
        monkeypatch.setattr(databricks.sdk, "WorkspaceClient", fake.connect)
        return fake

    @pytest.fixture
    def damaged_web(self, monkeypatch: pytest.MonkeyPatch, web: FakeWeb) -> None:
        damaged = replace(web, weather=b"not weather")
        monkeypatch.setattr(requests.Session, "get", damaged.get)

    def test_uploads_the_store_and_starts_the_job(
        self, command_line: CommandLine, workspace: FakeWorkspace
    ) -> None:
        outcome = command_line.ingest()
        assert outcome.code == 0
        assert outcome.printed["skipped"] == ["flights"]
        assert outcome.printed["collected"] == list(LABELS[1:])
        assert outcome.printed["databricks"] == {
            "upload": upload_part(
                "done", uploaded=STORE_FILES, deleted=0, already_present=0
            ),
            "job": STARTED,
        }
        assert len(workspace.files.raw_paths) == STORE_FILES
        assert [path for path in workspace.files.raw_paths if "/flights/" in path] == []
        assert workspace.jobs.started == [JOB_ID]

    def test_both_commands_report_and_start_when_nothing_is_new(
        self, command_line: CommandLine, workspace: FakeWorkspace
    ) -> None:
        command_line.ingest()
        outcome = command_line.ingest()
        assert outcome == command_line.run_module()
        assert outcome.printed["databricks"] == {
            "upload": upload_part(
                "done", uploaded=0, deleted=0, already_present=STORE_FILES
            ),
            "job": STARTED,
        }
        assert workspace.jobs.started == [JOB_ID] * 3

    def test_limited_run_uploads_the_whole_store(
        self, workspace: FakeWorkspace, complete_lake: CommandLine
    ) -> None:
        outcome = complete_lake.ingest("--source", "airports")
        assert outcome.code == 0
        assert len(workspace.files.raw_paths) == STORE_FILES
        assert workspace.jobs.started == [JOB_ID] * 2

    @pytest.mark.usefixtures("damaged_web")
    def test_failed_collection_uploads_and_holds_back_the_job(
        self, command_line: CommandLine, workspace: FakeWorkspace
    ) -> None:
        outcome = command_line.ingest()
        assert outcome.code == 1
        assert outcome.printed["databricks"] == {
            "upload": upload_part("done", uploaded=1, deleted=0, already_present=0),
            "job": job_part("held_back", "collection failed"),
        }
        assert workspace.jobs.started == []

    @pytest.mark.parametrize(
        ("broken", "reason"),
        [
            pytest.param(
                FakeWorkspace(
                    files=FakeFiles(upload_error=PermissionDenied(f"{HOST} no"))
                ),
                "Databricks upload failed for /Volumes/",
                id="sdk",
            ),
            pytest.param(
                FakeWorkspace(files=FakeFiles(upload_error=RuntimeError(HOST))),
                "RuntimeError",
                id="unexpected",
            ),
        ],
    )
    def test_failed_upload_holds_back_the_job(
        self,
        command_line: CommandLine,
        workspace: FakeWorkspace,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        broken: FakeWorkspace,
        reason: str,
    ) -> None:
        monkeypatch.setattr(databricks.sdk, "WorkspaceClient", broken.connect)
        outcome = command_line.ingest()
        steps = outcome.printed["databricks"]
        assert outcome.code == 1
        assert isinstance(steps, dict)
        assert steps["upload"]["status"] == "failed"
        assert steps["upload"]["reason"].startswith(reason)
        assert steps["job"] == job_part("held_back", "upload failed")
        assert broken.jobs.started == []
        assert HOST not in json.dumps(outcome.printed)
        assert HOST not in caplog.text
        assert "Traceback" not in caplog.text

    def test_failed_login_holds_back_the_upload_and_the_job(
        self,
        command_line: CommandLine,
        workspace: FakeWorkspace,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        broken = replace(workspace, login_error=ValueError(HOST))
        monkeypatch.setattr(databricks.sdk, "WorkspaceClient", broken.connect)
        outcome = command_line.ingest()
        steps = outcome.printed["databricks"]
        state = outcome.printed["state"]
        assert outcome.code == 1
        assert isinstance(steps, dict)
        assert isinstance(state, dict)
        assert state["restore"]["status"] == "failed"
        assert state["restore"]["reason"].startswith(
            "Databricks login failed: ValueError"
        )
        assert steps["upload"] == upload_part("held_back", "restore failed")
        assert steps["job"] == job_part("held_back", "restore failed")
        assert broken.jobs.started == []
        assert HOST not in json.dumps(outcome.printed)
        assert HOST not in caplog.text
        assert "Traceback" not in caplog.text

    @pytest.mark.parametrize(
        ("jobs", "reason"),
        [
            pytest.param(
                FakeJobs(notebooks=NOTEBOOKS[:1]),
                "job was not started; expected notebooks",
                id="refused",
            ),
            pytest.param(
                FakeJobs(run_error=PermissionDenied(f"{HOST} no")),
                "Databricks run_now failed for the job: PermissionDenied",
                id="rejected",
            ),
            pytest.param(
                FakeJobs(run_error=KeyError(HOST)), "KeyError", id="unexpected"
            ),
        ],
    )
    def test_failed_job_step_exits_with_failure(
        self,
        command_line: CommandLine,
        workspace: FakeWorkspace,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        jobs: FakeJobs,
        reason: str,
    ) -> None:
        broken = replace(workspace, jobs=jobs)
        monkeypatch.setattr(databricks.sdk, "WorkspaceClient", broken.connect)
        outcome = command_line.ingest()
        steps = outcome.printed["databricks"]
        assert outcome.code == 1
        assert isinstance(steps, dict)
        assert steps["upload"]["status"] == "done"
        assert steps["job"]["status"] == "failed"
        assert steps["job"]["reason"].startswith(reason)
        assert HOST not in json.dumps(outcome.printed)
        assert HOST not in caplog.text
        assert "Traceback" not in caplog.text

    @pytest.mark.parametrize(
        ("job_id", "code", "job"),
        [
            pytest.param("", 0, job_part("skipped", NO_JOB_ID), id="missing"),
            pytest.param(
                "abc",
                1,
                job_part(
                    "failed",
                    "DATABRICKS_PIPELINE_JOB_ID must be a positive whole number",
                ),
                id="malformed",
            ),
        ],
    )
    def test_unusable_job_id_still_uploads(
        self,
        command_line: CommandLine,
        workspace: FakeWorkspace,
        monkeypatch: pytest.MonkeyPatch,
        job_id: str,
        code: int,
        job: dict[str, object],
    ) -> None:
        monkeypatch.setenv("DATABRICKS_PIPELINE_JOB_ID", job_id)
        outcome = command_line.ingest()
        steps = outcome.printed["databricks"]
        assert outcome.code == code
        assert isinstance(steps, dict)
        assert steps["job"] == job
        assert len(workspace.files.raw_paths) == STORE_FILES
        assert workspace.jobs.started == []

    def test_job_id_without_login_settings_skips_both(
        self, command_line: CommandLine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATABRICKS_PIPELINE_JOB_ID", str(JOB_ID))
        outcome = command_line.ingest()
        assert outcome.code == 0
        assert outcome.printed["databricks"] == {
            "upload": upload_part("skipped", UPLOAD_OFF),
            "job": job_part("skipped", UPLOAD_OFF),
        }

    @pytest.mark.usefixtures("workspace")
    def test_logs_the_link_only_in_the_report_and_no_sdk_warnings(
        self, command_line: CommandLine, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        command_line.ingest()
        others = [
            record.getMessage()
            for record in caplog.records
            if not hasattr(record, "report")
        ]
        assert [message for message in others if HOST in message] == []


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
        assert parsed.pop("debug") is False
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
