import re
from pathlib import Path

import pytest

from flightdelay.cli import Command, build_parser

COMMAND_FLAGS = {
    Command.FLIGHTS: (
        "--root",
        "--year",
        "--month",
        "--shared-root",
        "--force",
        "--debug",
    ),
    Command.AIRPORTS: ("--root", "--shared-root", "--force", "--debug"),
    Command.WEATHER: ("--root", "--year", "--airport", "--force", "--debug"),
    Command.COMPACT: ("--root", "--year", "--force", "--debug"),
    Command.AUDIT: ("--root", "--debug"),
    Command.INGEST: (
        "--source",
        "--root",
        "--shared-root",
        "--from",
        "--until",
        "--first-copy",
        "--debug",
    ),
}
FLAG_ARGUMENTS = {
    "--root": ("--root", "elsewhere"),
    "--year": ("--year", "2023"),
    "--month": ("--month", "1"),
    "--airport": ("--airport", "ATL"),
    "--force": ("--force",),
    "--shared-root": ("--shared-root", "shared"),
    "--source": ("--source", "weather"),
    "--from": ("--from", "2023-01"),
    "--until": ("--until", "2023-01"),
    "--first-copy": ("--first-copy",),
    "--debug": ("--debug",),
}
FLAG_NAMES = {
    "--from": "start",
    "--until": "end",
    "--first-copy": "first_copy",
    "--shared-root": "shared_root",
}


class TestCommandHelp:
    @pytest.mark.parametrize("command", list(Command))
    def test_lists_only_the_options_of_the_command(
        self, capsys: pytest.CaptureFixture[str], command: Command
    ) -> None:
        with pytest.raises(SystemExit) as exit_info:
            build_parser().parse_args([command, "--help"])
        assert exit_info.value.code == 0
        listed = re.findall(
            r"^\s+(?:-h, )?(--[a-z-]+)", capsys.readouterr().out, re.MULTILINE
        )
        assert listed == ["--help", *COMMAND_FLAGS[command]]


class TestCommandOptions:
    @pytest.mark.parametrize(
        ("command", "flag"),
        [
            pytest.param(command, flag, id=f"{command}{flag}")
            for command, flags in COMMAND_FLAGS.items()
            for flag in flags
        ],
    )
    def test_accepts_its_option_after_the_command(
        self, command: Command, flag: str
    ) -> None:
        parsed = build_parser().parse_args([command, *FLAG_ARGUMENTS[flag]])
        defaults = build_parser().parse_args([command])
        assert parsed.command == command
        name = FLAG_NAMES.get(flag, flag.removeprefix("--"))
        assert vars(parsed)[name] != vars(defaults)[name]

    @pytest.mark.parametrize(
        ("command", "flag"),
        [
            pytest.param(command, flag, id=f"{command}{flag}")
            for command, flags in COMMAND_FLAGS.items()
            for flag in FLAG_ARGUMENTS
            if flag not in flags
        ],
    )
    def test_refuses_an_option_of_another_command(
        self, capsys: pytest.CaptureFixture[str], command: Command, flag: str
    ) -> None:
        with pytest.raises(SystemExit) as exit_info:
            build_parser().parse_args([command, *FLAG_ARGUMENTS[flag]])
        assert exit_info.value.code == 2
        assert f"unrecognized arguments: {flag}" in capsys.readouterr().err

    @pytest.mark.parametrize(
        "root_arguments",
        [
            pytest.param(["--root", "elsewhere"], id="separate-value"),
            pytest.param(["--root=elsewhere"], id="joined-value"),
        ],
    )
    @pytest.mark.parametrize("command", list(Command))
    def test_refuses_root_before_the_command(
        self,
        capsys: pytest.CaptureFixture[str],
        command: Command,
        root_arguments: list[str],
    ) -> None:
        with pytest.raises(SystemExit) as exit_info:
            build_parser().parse_args([*root_arguments, command])
        assert exit_info.value.code == 2
        assert "error: " in capsys.readouterr().err

    @pytest.mark.parametrize("command", list(Command))
    def test_defaults_root_to_the_data_folder(self, command: Command) -> None:
        assert build_parser().parse_args([command]).root == Path("data")
