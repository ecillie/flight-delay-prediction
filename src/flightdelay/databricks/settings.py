"""Read from the environment which Databricks steps are on, and build the client."""

from collections.abc import Mapping

import databricks.sdk
from databricks.sdk.errors import DatabricksError

from flightdelay.databricks.errors import InvalidJobIdError, LoginFailedError, Variable


def read_value(environ: Mapping[str, str], variable: Variable) -> str:
    return environ.get(variable, "").strip()


def is_upload_enabled(environ: Mapping[str, str]) -> bool:
    return any(
        read_value(environ, variable) for variable in (Variable.HOST, Variable.PROFILE)
    )


def read_job_id(environ: Mapping[str, str]) -> int | None:
    text = read_value(environ, Variable.JOB_ID)
    if not text or not is_upload_enabled(environ):
        return None
    if not (text.isascii() and text.isdigit()) or int(text) == 0:
        raise InvalidJobIdError(variable=Variable.JOB_ID)
    return int(text)


def create_client() -> databricks.sdk.WorkspaceClient:
    try:
        return databricks.sdk.WorkspaceClient()
    except (ValueError, DatabricksError, OSError) as err:
        raise LoginFailedError(error=err) from err
