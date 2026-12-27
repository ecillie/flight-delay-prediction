"""Restore, save and upload the store, start the job, and report each step."""

import logging
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from enum import StrEnum, auto

from databricks.sdk import WorkspaceClient

from flightdelay.databricks.errors import (
    InvalidJobIdError,
    JobRefusedError,
    JobRequestError,
    LoginFailedError,
    ManifestUnreadableError,
    NewerStateError,
    Variable,
    VolumeBlockedError,
    VolumeMismatchError,
    VolumeRequestError,
)
from flightdelay.databricks.jobs import Jobs, start_job
from flightdelay.databricks.restore import NoStoredStateError, restore_state
from flightdelay.databricks.save import DamagedStateError, save_state
from flightdelay.databricks.services import VolumeFiles, upload_store
from flightdelay.databricks.settings import (
    create_client,
    is_upload_enabled,
    read_job_id,
    read_value,
)
from flightdelay.databricks.state import (
    StateFiles,
    StateOptions,
    StateVersion,
    find_latest_number,
)
from flightdelay.log import log_context
from flightdelay.storage.errors import (
    IntegrityError,
    StorageSpaceError,
    WriterBusyError,
)
from flightdelay.storage.store import RemoteCopy, Store

REPORTED_BY_MESSAGE = (
    DamagedStateError,
    IntegrityError,
    InvalidJobIdError,
    JobRefusedError,
    JobRequestError,
    LoginFailedError,
    ManifestUnreadableError,
    NewerStateError,
    NoStoredStateError,
    StorageSpaceError,
    VolumeBlockedError,
    VolumeMismatchError,
    VolumeRequestError,
    WriterBusyError,
)
UPLOAD_OFF = f"neither {Variable.HOST} nor {Variable.PROFILE} is set"


class StepStatus(StrEnum):
    DONE = auto()
    SKIPPED = auto()
    HELD_BACK = auto()
    FAILED = auto()


@dataclass(slots=True, kw_only=True, frozen=True)
class RestoreStep:
    status: StepStatus
    reason: str | None = None
    number: int | None = None
    partitions: int | None = None


@dataclass(slots=True, kw_only=True, frozen=True)
class SaveStep:
    status: StepStatus
    reason: str | None = None
    number: int | None = None
    uploaded: int | None = None
    already_present: int | None = None


@dataclass(slots=True, kw_only=True, frozen=True)
class StateReport:
    restore: RestoreStep
    save: SaveStep


@dataclass(slots=True, kw_only=True, frozen=True)
class Restoration:
    client: WorkspaceClient | None = None
    step: RestoreStep | None = None
    version: StateVersion | None = None
    remote: RemoteCopy | None = None

    @property
    def stopped(self) -> bool:
        return self.step is not None and self.step.status == StepStatus.FAILED


@dataclass(slots=True, kw_only=True, frozen=True)
class UploadStep:
    status: StepStatus
    reason: str | None = None
    uploaded: int | None = None
    deleted: int | None = None
    already_present: int | None = None


@dataclass(slots=True, kw_only=True, frozen=True)
class JobStep:
    status: StepStatus
    reason: str | None = None
    run_id: int | None = None
    url: str | None = None


@dataclass(slots=True, kw_only=True, frozen=True)
class DeliveryReport:
    upload: UploadStep
    job: JobStep
    state: StateReport | None = None

    @property
    def has_failures(self) -> bool:
        statuses = [self.upload.status, self.job.status]
        if self.state is not None:
            statuses += [self.state.restore.status, self.state.save.status]
        return StepStatus.FAILED in statuses

    @property
    def as_dict(self) -> dict[str, object]:
        steps = {"upload": asdict(self.upload), "job": asdict(self.job)}
        if self.state is None:
            return {"databricks": steps}
        return {"state": asdict(self.state), "databricks": steps}


@contextmanager
def silence_sdk_warnings() -> Generator[None]:
    sdk_logger = logging.getLogger("databricks.sdk")
    previous = sdk_logger.level
    sdk_logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        sdk_logger.setLevel(previous)


def describe_failure(error: Exception) -> str:
    if isinstance(error, REPORTED_BY_MESSAGE):
        return str(error)
    return type(error).__name__


def find_first_copy_violation(store: Store, files: StateFiles) -> str | None:
    if len(store.manifest.records()) == 0:
        return "--first-copy needs a local store that holds data; check --root"
    if find_latest_number(files, StateOptions()) is not None:
        return "stored state already exists; run again without --first-copy"
    return None


def start_first_copy(store: Store, client: WorkspaceClient) -> Restoration:
    if violation := find_first_copy_violation(store, client.files):
        step = RestoreStep(status=StepStatus.FAILED, reason=violation)
        return Restoration(client=client, step=step)
    reason = "--first-copy saves the local store as the first state"
    step = RestoreStep(status=StepStatus.SKIPPED, reason=reason)
    return Restoration(client=client, step=step)


def restore_stored_state(store: Store, client: WorkspaceClient) -> Restoration:
    result = restore_state(store, client.files)
    step = RestoreStep(
        status=StepStatus.DONE,
        number=result.version.number,
        partitions=len(result.version.records),
    )
    return Restoration(
        client=client, step=step, version=result.version, remote=result.remote
    )


def describe_restore_failure(error: Exception) -> str:
    if isinstance(error, NoStoredStateError):
        return f"{error}; to make the first copy, run again with --first-copy"
    return describe_failure(error)


def open_state(
    store: Store, environ: Mapping[str, str], *, first_copy: bool
) -> Restoration:
    if not is_upload_enabled(environ):
        if not first_copy:
            return Restoration()
        reason = f"--first-copy needs Databricks, but {UPLOAD_OFF}"
        return Restoration(step=RestoreStep(status=StepStatus.FAILED, reason=reason))
    start = start_first_copy if first_copy else restore_stored_state
    try:
        with log_context("databricks", "restore"), silence_sdk_warnings():
            return start(store, create_client())
    except Exception as error:
        reason = describe_restore_failure(error)
        return Restoration(step=RestoreStep(status=StepStatus.FAILED, reason=reason))


def save_store(
    store: Store, files: StateFiles, after: StateVersion | None
) -> tuple[SaveStep, str | None]:
    try:
        with log_context("databricks", "save"):
            result = save_state(store, files, after=after)
    except NewerStateError as error:
        reason = describe_failure(error)
        return SaveStep(status=StepStatus.FAILED, reason=reason), "save refused"
    except Exception as error:
        reason = describe_failure(error)
        return SaveStep(status=StepStatus.FAILED, reason=reason), None
    step = SaveStep(
        status=StepStatus.DONE,
        number=result.version.number,
        uploaded=result.uploaded,
        already_present=result.already_present,
    )
    return step, None


def deliver_upload(store: Store, files: VolumeFiles) -> UploadStep:
    try:
        with log_context("databricks", "upload"):
            result = upload_store(store, files)
    except Exception as error:
        return UploadStep(status=StepStatus.FAILED, reason=describe_failure(error))
    return UploadStep(
        status=StepStatus.DONE,
        uploaded=result.uploaded,
        deleted=result.deleted,
        already_present=result.already_present,
    )


def find_job_id(environ: Mapping[str, str]) -> int | InvalidJobIdError | None:
    try:
        return read_job_id(environ)
    except InvalidJobIdError as error:
        return error


def deliver_job(
    environ: Mapping[str, str], jobs: Jobs | None, *, hold: str | None
) -> JobStep:
    job_id = find_job_id(environ)
    if job_id is None:
        missing = f"{Variable.JOB_ID} is not set"
        reason = UPLOAD_OFF if read_value(environ, Variable.JOB_ID) else missing
        return JobStep(status=StepStatus.SKIPPED, reason=reason)
    if hold is not None:
        return JobStep(status=StepStatus.HELD_BACK, reason=hold)
    if jobs is None:
        return JobStep(status=StepStatus.HELD_BACK, reason="upload failed")
    if isinstance(job_id, InvalidJobIdError):
        return JobStep(status=StepStatus.FAILED, reason=describe_failure(job_id))
    try:
        with log_context("databricks", "job"):
            run = start_job(jobs, job_id)
    except Exception as error:
        return JobStep(status=StepStatus.FAILED, reason=describe_failure(error))
    return JobStep(status=StepStatus.DONE, run_id=run.run_id, url=run.url)


def hold_back(
    environ: Mapping[str, str], state: StateReport, reason: str
) -> DeliveryReport:
    upload = UploadStep(status=StepStatus.HELD_BACK, reason=reason)
    job = deliver_job(environ, None, hold=reason)
    return DeliveryReport(upload=upload, job=job, state=state)


def deliver_store(
    store: Store,
    environ: Mapping[str, str],
    restoration: Restoration,
    *,
    collection_failed: bool,
) -> DeliveryReport:
    restore, client = restoration.step, restoration.client
    if restore is not None and restoration.stopped:
        reason = "restore failed"
        held = SaveStep(status=StepStatus.HELD_BACK, reason=reason)
        return hold_back(environ, StateReport(restore=restore, save=held), reason)
    hold = "collection failed" if collection_failed else None
    if restore is None or client is None:
        upload = UploadStep(status=StepStatus.SKIPPED, reason=UPLOAD_OFF)
        return DeliveryReport(upload=upload, job=deliver_job(environ, None, hold=hold))
    with silence_sdk_warnings():
        save, refusal = save_store(store, client.files, restoration.version)
        state = StateReport(restore=restore, save=save)
        if refusal is not None:
            return hold_back(environ, state, refusal)
        upload = deliver_upload(store, client.files)
        jobs = client.jobs if upload.status == StepStatus.DONE else None
        job = deliver_job(environ, jobs, hold=hold)
    return DeliveryReport(upload=upload, job=job, state=state)
