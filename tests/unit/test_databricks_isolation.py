"""The suite-wide guard that keeps every test away from a Databricks workspace."""

import os
import socket
from collections.abc import Callable, Generator
from dataclasses import dataclass
from pathlib import Path

import databricks.sdk
import pytest
from databricks.sdk.config import Config


@dataclass(slots=True, kw_only=True, frozen=True)
class ReplacementClient:
    pass


@pytest.fixture(scope="module", autouse=True)
def logged_in_shell(tmp_path_factory: pytest.TempPathFactory) -> Generator[None]:
    home = tmp_path_factory.mktemp("logged-in-home")
    home.joinpath(".databrickscfg").write_text("[DEFAULT]\n")
    settings = {
        "HOME": str(home),
        "DATABRICKS_HOST": "https://example.invalid",
        "DATABRICKS_CONFIG_PROFILE": "none",
        "DATABRICKS_PIPELINE_JOB_ID": "1",
        "DATABRICKS_TOKEN": "not-a-token",
    }
    with pytest.MonkeyPatch.context() as patch:
        for name, value in settings.items():
            patch.setenv(name, value)
        yield


class TestDatabricksIsolation:
    @pytest.fixture
    def lookups(self, monkeypatch: pytest.MonkeyPatch) -> list[object]:
        hosts: list[object] = []

        def record_lookup(host: object, *args: object, **kwargs: object) -> None:
            hosts.append(host)
            raise OSError("network is off in this test")

        monkeypatch.setattr(socket, "getaddrinfo", record_lookup)
        return hosts

    def test_shell_settings_are_unset(self) -> None:
        assert [name for name in os.environ if name.startswith("DATABRICKS_")] == []

    def test_home_config_file_is_out_of_reach(self) -> None:
        assert not Path("~/.databrickscfg").expanduser().exists()

    @pytest.mark.parametrize(
        "open_client",
        [
            pytest.param(databricks.sdk.WorkspaceClient, id="workspace-client"),
            pytest.param(Config, id="config"),
        ],
    )
    def test_opening_a_real_client_fails(
        self, open_client: Callable[[], object], lookups: list[object]
    ) -> None:
        with pytest.raises(pytest.fail.Exception, match="real Databricks client"):
            open_client()

        assert lookups == []

    def test_a_test_may_replace_the_client_constructor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(databricks.sdk, "WorkspaceClient", ReplacementClient)

        assert databricks.sdk.WorkspaceClient() == ReplacementClient()
