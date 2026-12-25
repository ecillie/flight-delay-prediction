"""Upload the local store to Databricks, then start the job, and report both steps."""

import logging
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from enum import StrEnum, auto

from flightdelay.databricks.errors import (
    InvalidJobIdError,
    JobRefusedError,
    JobRequestError,
    LoginFailedError,
    Variable,
    VolumeBlockedError,
    VolumeMismatchError,
    VolumeRequestError,
)
from flightdelay.databricks.jobs import Jobs, start_job
from flightdelay.databricks.services import upload_store
from flightdelay.databricks.settings import (
    create_client,
    is_upload_enabled,
    read_job_id,
    read_value,
)
from flightdelay.storage.errors import IntegrityError
from flightdelay.storage.store import Store

REPORTED_BY_MESSAGE = (
    IntegrityError,
    InvalidJobIdError,
    JobRefusedError,
    JobRequestError,
    LoginFailedError,
    VolumeBlockedError,
    VolumeMismatchError,
    VolumeRequestError,
)
UPLOAD_OFF = f"neither {Variable.HOST} nor {Variable.PROFILE} is set"


class StepStatus(StrEnum):
    DONE = auto()
    SKIPPED = auto()
    HELD_BACK = auto()
    FAILED = auto()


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

    @property
    def has_failures(self) -> bool:
        return StepStatus.FAILED in (self.upload.status, self.job.status)

    @property
    def as_dict(self) -> dict[str, object]:
        return asdict(self)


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


def deliver_upload(
    store: Store, environ: Mapping[str, str]
) -> tuple[UploadStep, Jobs | None]:
    if not is_upload_enabled(environ):
        return UploadStep(status=StepStatus.SKIPPED, reason=UPLOAD_OFF), None
    try:
        client = create_client()
        result = upload_store(store, client.files)
    except Exception as error:
        reason = describe_failure(error)
        return UploadStep(status=StepStatus.FAILED, reason=reason), None
    step = UploadStep(
        status=StepStatus.DONE,
        uploaded=result.uploaded,
        deleted=result.deleted,
        already_present=result.already_present,
    )
    return step, client.jobs


def find_job_id(environ: Mapping[str, str]) -> int | InvalidJobIdError | None:
    try:
        return read_job_id(environ)
    except InvalidJobIdError as error:
        return error


def deliver_job(
    environ: Mapping[str, str], jobs: Jobs | None, *, collection_failed: bool
) -> JobStep:
    job_id = find_job_id(environ)
    if job_id is None:
        missing = f"{Variable.JOB_ID} is not set"
        reason = UPLOAD_OFF if read_value(environ, Variable.JOB_ID) else missing
        return JobStep(status=StepStatus.SKIPPED, reason=reason)
    if collection_failed or jobs is None:
        reason = "collection failed" if collection_failed else "upload failed"
        return JobStep(status=StepStatus.HELD_BACK, reason=reason)
    if isinstance(job_id, InvalidJobIdError):
        return JobStep(status=StepStatus.FAILED, reason=describe_failure(job_id))
    try:
        run = start_job(jobs, job_id)
    except Exception as error:
        return JobStep(status=StepStatus.FAILED, reason=describe_failure(error))
    return JobStep(status=StepStatus.DONE, run_id=run.run_id, url=run.url)


def deliver_store(
    store: Store, environ: Mapping[str, str], *, collection_failed: bool
) -> DeliveryReport:
    with silence_sdk_warnings():
        upload, jobs = deliver_upload(store, environ)
        job = deliver_job(environ, jobs, collection_failed=collection_failed)
    return DeliveryReport(upload=upload, job=job)
