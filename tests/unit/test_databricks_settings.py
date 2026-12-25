"""Which Databricks steps the environment turns on, and how the client is built."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

import databricks.sdk
import pytest
import requests
from databricks.sdk.errors import DatabricksError

from flightdelay.databricks.errors import InvalidJobIdError, LoginFailedError
from flightdelay.databricks.settings import (
    create_client,
    is_upload_enabled,
    read_job_id,
)

HOST = "https://private-workspace.invalid"
PROFILE = "private-profile"
TOKEN = "dapi-private-token"


@dataclass(slots=True, kw_only=True, frozen=True)
class RecordedClient:
    arguments: tuple[object, ...]
    options: Mapping[str, object]


def record_client(*args: object, **kwargs: object) -> RecordedClient:
    return RecordedClient(arguments=args, options=kwargs)


@dataclass(slots=True, kw_only=True, frozen=True)
class RefusingClient:
    error: Exception

    def __call__(self) -> NoReturn:
        raise self.error


class TestStepsFromEnvironment:
    @pytest.fixture
    def home_config(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        tmp_path.joinpath(".databrickscfg").write_text(
            f"[DEFAULT]\nhost = {HOST}\ntoken = {TOKEN}\n"
        )

    @pytest.mark.usefixtures("home_config")
    @pytest.mark.parametrize(
        "environ",
        [
            pytest.param({}, id="nothing-set"),
            pytest.param(
                {"DATABRICKS_HOST": "", "DATABRICKS_CONFIG_PROFILE": "  "},
                id="blank-values",
            ),
            pytest.param({"DATABRICKS_TOKEN": TOKEN}, id="token-only"),
            pytest.param({"DATABRICKS_PIPELINE_JOB_ID": "77"}, id="job-id-only"),
            pytest.param({"DATABRICKS_PIPELINE_JOB_ID": "x"}, id="bad-job-id-only"),
        ],
    )
    def test_without_host_or_profile_both_steps_are_off(
        self, environ: dict[str, str]
    ) -> None:
        assert not is_upload_enabled(environ)
        assert read_job_id(environ) is None

    @pytest.mark.parametrize(
        "environ",
        [
            pytest.param({"DATABRICKS_HOST": HOST}, id="host"),
            pytest.param({"DATABRICKS_CONFIG_PROFILE": PROFILE}, id="profile"),
            pytest.param(
                {"DATABRICKS_HOST": HOST, "DATABRICKS_PIPELINE_JOB_ID": " "},
                id="blank-job-id",
            ),
        ],
    )
    def test_without_a_job_id_only_the_upload_is_on(
        self, environ: dict[str, str]
    ) -> None:
        assert is_upload_enabled(environ)
        assert read_job_id(environ) is None

    def test_a_job_id_is_read_as_a_number(self) -> None:
        environ = {"DATABRICKS_HOST": HOST, "DATABRICKS_PIPELINE_JOB_ID": " 77 "}

        assert read_job_id(environ) == 77

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param("my-secret-job", id="text"),
            pytest.param("0", id="zero"),
            pytest.param("-7", id="negative"),
            pytest.param("7.5", id="fraction"),
            pytest.param("1_000", id="separator"),
            pytest.param("\u00b2", id="superscript-digit"),
        ],
    )
    def test_a_bad_job_id_names_the_variable_only(self, value: str) -> None:
        environ = {"DATABRICKS_HOST": HOST, "DATABRICKS_PIPELINE_JOB_ID": value}

        with pytest.raises(InvalidJobIdError) as caught:
            read_job_id(environ)

        assert "DATABRICKS_PIPELINE_JOB_ID" in str(caught.value)
        assert value not in str(caught.value)
        assert is_upload_enabled(environ)


class TestClientCreation:
    @pytest.fixture
    def recording_sdk(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(databricks.sdk, "WorkspaceClient", record_client)

    @pytest.fixture(
        params=[
            pytest.param(ValueError, id="bad-login"),
            pytest.param(DatabricksError, id="databricks"),
            pytest.param(requests.ConnectionError, id="request"),
            pytest.param(TimeoutError, id="timeout"),
            pytest.param(OSError, id="os"),
        ]
    )
    def refusal(
        self, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
    ) -> Exception:
        error = request.param(f"host={HOST} token={TOKEN} profile={PROFILE}")
        monkeypatch.setattr(
            databricks.sdk, "WorkspaceClient", RefusingClient(error=error)
        )
        return error

    @pytest.mark.usefixtures("recording_sdk")
    def test_the_sdk_is_left_to_find_the_login(self) -> None:
        assert create_client() == RecordedClient(arguments=(), options={})

    def test_a_failed_login_keeps_the_original_text_out(
        self, refusal: Exception
    ) -> None:
        with pytest.raises(LoginFailedError) as caught:
            create_client()

        message = str(caught.value)
        assert type(refusal).__name__ in message
        assert "DATABRICKS_HOST" in message
        assert "DATABRICKS_CONFIG_PROFILE" in message
        assert [text for text in (HOST, TOKEN, PROFILE) if text in message] == []
        assert caught.value.__cause__ is refusal
