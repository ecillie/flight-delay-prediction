from enum import StrEnum, auto

from flightdelay.databricks.domain import Blocker


class VolumeAction(StrEnum):
    LIST = auto()
    CREATE_DIRECTORY = auto()
    UPLOAD = auto()
    DOWNLOAD = auto()
    DELETE = auto()


class Variable(StrEnum):
    HOST = "DATABRICKS_HOST"
    PROFILE = "DATABRICKS_CONFIG_PROFILE"
    JOB_ID = "DATABRICKS_PIPELINE_JOB_ID"


class InvalidJobIdError(Exception):
    def __init__(self, *, variable: Variable) -> None:
        super().__init__(f"{variable} must be a positive whole number")
        self.variable = variable


class LoginFailedError(Exception):
    def __init__(self, *, error: BaseException) -> None:
        super().__init__(
            f"Databricks login failed: {type(error).__name__}; check "
            f"{Variable.HOST}, {Variable.PROFILE} and the login they select"
        )


class VolumeBlockedError(Exception):
    def __init__(self, *, blockers: tuple[Blocker, ...]) -> None:
        details = ", ".join(f"{item.path} ({item.reason})" for item in blockers)
        super().__init__(f"volume left unchanged, blocked by: {details}")
        self.blockers = blockers


class VolumeMismatchError(Exception):
    def __init__(self, *, paths: tuple[str, ...]) -> None:
        super().__init__(f"volume differs from the store at: {', '.join(paths)}")
        self.paths = paths


class VolumeRequestError(Exception):
    def __init__(
        self, *, action: VolumeAction, path: str, error: BaseException
    ) -> None:
        super().__init__(
            f"Databricks {action} failed for {path}: {type(error).__name__}"
        )
        self.action = action
        self.path = path


class NewerStateError(Exception):
    def __init__(self, *, number: int) -> None:
        super().__init__(f"newer state exists: manifest {number} is already taken")
        self.number = number


class ManifestUnreadableError(Exception):
    def __init__(self, *, name: str) -> None:
        super().__init__(f"state manifest {name} cannot be read")
        self.name = name


class JobAction(StrEnum):
    GET = auto()
    RUN_NOW = auto()


class JobRefusedError(Exception):
    def __init__(self, *, expected: tuple[str, ...], found: tuple[str, ...]) -> None:
        super().__init__(
            "job was not started; expected notebooks, each depending on "
            f"the one before: {', '.join(expected)}; found: "
            f"{', '.join(found) or 'none'}"
        )
        self.expected = expected
        self.found = found


class JobRequestError(Exception):
    def __init__(self, *, action: JobAction, error: BaseException) -> None:
        super().__init__(
            f"Databricks {action} failed for the job: {type(error).__name__}"
        )
        self.action = action
