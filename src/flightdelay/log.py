"""Log to the terminal as text and to a dated file as one JSON object per line."""

import argparse
import json
import logging
import os
import sys
import time
import uuid
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import NoReturn

PACKAGE = "flightdelay"
LOG_DIR_VARIABLE = "FLIGHTDELAY_LOG_DIR"
RUN_ID = uuid.uuid4().hex
RECORD_ATTRIBUTES = frozenset(vars(logging.makeLogRecord({}))) | {"message", "asctime"}
ROUTING_ATTRIBUTES = frozenset({"file_only"})

logger = logging.getLogger(__name__)


@dataclass(slots=True, kw_only=True, frozen=True)
class Service:
    name: str | None = None
    kind: str | None = None


current_service: ContextVar[Service] = ContextVar("current_service", default=Service())


def find_service(record: logging.LogRecord) -> Service:
    context = current_service.get()
    return Service(
        name=getattr(record, "service", context.name),
        kind=getattr(record, "service_type", context.kind),
    )


class TerminalHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        if getattr(record, "file_only", False):
            return
        try:
            sys.stderr.write(self.format(record) + "\n")
            sys.stderr.flush()
        except Exception:
            self.handleError(record)


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        head = [self.formatTime(record, "%H:%M:%S"), record.levelname]
        service = find_service(record)
        if label := "/".join(filter(None, (service.name, service.kind))):
            head.append(label)
        return f"{' '.join(head)}  {record.getMessage()}"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        service = find_service(record)
        written = datetime.fromtimestamp(record.created).astimezone()
        entry = {
            key: value
            for key, value in vars(record).items()
            if key not in RECORD_ATTRIBUTES | ROUTING_ATTRIBUTES
        }
        entry |= {
            "time": written.isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "service": service.name,
            "service_type": service.kind,
            "msg": record.getMessage(),
            "run_id": RUN_ID,
            "logger": record.name,
            "line": record.lineno,
        }
        if record.exc_info and (error_type := record.exc_info[0]) is not None:
            entry["error_type"] = error_type.__name__
            entry["traceback"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


class OtherLibraryHandler(logging.StreamHandler):
    def filter(self, record: logging.LogRecord) -> bool:
        return record.name.partition(".")[0] not in (PACKAGE, "py")


def claim_root_logger() -> None:
    root = logging.getLogger()
    if any(isinstance(item, OtherLibraryHandler) for item in root.handlers):
        return
    handler = OtherLibraryHandler()
    handler.setLevel(logging.WARNING)
    root.addHandler(handler)


def find_log_directory() -> Path:
    return Path(os.environ.get(LOG_DIR_VARIABLE) or ".logs")


def open_log_file(package: logging.Logger) -> None:
    path = find_log_directory().joinpath(f"{PACKAGE}-{datetime.now():%Y-%m-%d}.log")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
    except OSError as error:
        logger.warning("No log file for this run: %s", error)
        return
    handler.setFormatter(JsonFormatter())
    package.addHandler(handler)
    logging.getLogger("py.warnings").addHandler(handler)


def configure_logging(*, debug: bool = False) -> None:
    claim_root_logger()
    package = logging.getLogger(PACKAGE)
    package.setLevel(logging.DEBUG)
    terminal = next(
        (item for item in package.handlers if isinstance(item, TerminalHandler)), None
    )
    if terminal is None:
        terminal = TerminalHandler(logging.INFO)
        terminal.setFormatter(TextFormatter())
        package.addHandler(terminal)
        logging.captureWarnings(True)
        logging.getLogger("py.warnings").addHandler(terminal)
    if debug:
        terminal.setLevel(logging.DEBUG)
    if not any(isinstance(item, logging.FileHandler) for item in package.handlers):
        open_log_file(package)


def reset_logging() -> None:
    package = logging.getLogger(PACKAGE)
    warnings = logging.getLogger("py.warnings")
    logging.captureWarnings(False)
    for handler in tuple(package.handlers):
        package.removeHandler(handler)
        warnings.removeHandler(handler)
        handler.close()
    package.setLevel(logging.NOTSET)
    root = logging.getLogger()
    for handler in tuple(root.handlers):
        if isinstance(handler, OtherLibraryHandler):
            root.removeHandler(handler)


@contextmanager
def log_context(name: str | None = None, kind: str | None = None) -> Generator[None]:
    outer = current_service.get()
    token = current_service.set(
        Service(
            name=outer.name if name is None else name,
            kind=outer.kind if kind is None else kind,
        )
    )
    try:
        yield
    finally:
        current_service.reset(token)


def run_logged(action: Callable[[], int], name: str) -> int:
    with log_context(name):
        started = time.perf_counter()
        logger.info("started")
        try:
            code = action()
        except BaseException:
            duration = time.perf_counter() - started
            extra = {"duration_seconds": duration, "file_only": True}
            logger.exception("failed", extra=extra)
            raise
        extra = {"duration_seconds": time.perf_counter() - started, "exit_code": code}
        logger.log(
            logging.ERROR if code else logging.INFO,
            "failed" if code else "finished",
            extra=extra,
        )
    return code


class LoggingParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        configure_logging()
        extra = {"arguments": sys.argv[1:], "file_only": True}
        logger.error(message, extra=extra)
        super().error(message)


def add_debug_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--debug", action="store_true", help="show debug messages on the terminal"
    )


def configure_from(arguments: dict[str, object]) -> None:
    configure_logging(debug=bool(arguments.pop("debug")))
