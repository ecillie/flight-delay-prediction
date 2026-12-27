"""Terminal and file logging of one command."""

import json
import logging
import os
from pathlib import Path

import pytest

from flightdelay.cli import main
from flightdelay.log import (
    LOG_DIR_VARIABLE,
    configure_logging,
    log_context,
    run_logged,
)

logger = logging.getLogger("flightdelay.test")


def read_entries() -> list[dict[str, object]]:
    [path] = Path(os.environ[LOG_DIR_VARIABLE]).iterdir()
    return [json.loads(line) for line in path.read_text().splitlines()]


def fail() -> int:
    raise KeyError("missing")


class TestLogging:
    def test_file_gets_context_extras_and_debug_but_terminal_hides_debug(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        configure_logging()

        with log_context("ingestion", "flights"):
            logger.debug("quiet", extra={"rows": 3})
            logger.info("loud")

        output = capsys.readouterr()
        assert output.out == ""
        assert "INFO ingestion/flights  loud" in output.err
        assert "quiet" not in output.err
        first = read_entries()[0]
        assert (first["msg"], first["rows"], first["service"]) == (
            "quiet",
            3,
            "ingestion",
        )

    def test_a_library_logging_through_the_root_adds_no_second_line(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(logging.root, "handlers", [])
        configure_logging()

        logging.debug("from a library")
        logger.warning("once")
        logging.getLogger("library").warning("still shown")

        output = capsys.readouterr().err
        assert output.count("once") == 1
        assert output.count("still shown") == 1
        assert "from a library" not in output

    def test_failure_is_filed_with_its_traceback_only(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        configure_logging()

        with pytest.raises(KeyError):
            run_logged(fail, "audit")

        assert "Traceback" not in capsys.readouterr().err
        last = read_entries()[-1]
        assert (last["msg"], last["error_type"]) == ("failed", "KeyError")

    def test_rejected_command_line_is_filed(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit):
            main(["ingset"])

        last = read_entries()[-1]
        assert last["level"] == "ERROR"
        assert "invalid choice" in str(last["msg"])
        assert "invalid choice" in capsys.readouterr().err
