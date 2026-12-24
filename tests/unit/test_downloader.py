from collections.abc import Mapping
from dataclasses import dataclass, field
from io import BytesIO

import pytest
import requests
from requests.adapters import BaseAdapter

from flightdelay.ingestion.common.domain import HttpDownloader, NetworkOptions


@dataclass(slots=True, kw_only=True, frozen=True)
class Reply:
    status: int = 200
    body: bytes = b"data"
    headers: Mapping[str, str] = field(default_factory=dict)


type Outcome = Reply | requests.RequestException


class ScriptedAdapter(BaseAdapter):
    def __init__(self, outcomes: tuple[Outcome, ...]) -> None:
        super().__init__()
        self.remaining = list(outcomes)
        self.sent: list[requests.PreparedRequest] = []

    def send(
        self,
        request: requests.PreparedRequest,
        stream: bool = False,
        timeout: object = None,
        verify: object = True,
        cert: object = None,
        proxies: object = None,
    ) -> requests.Response:
        self.sent.append(request)
        outcome = self.remaining.pop(0)
        if isinstance(outcome, requests.RequestException):
            raise outcome
        response = requests.Response()
        response.status_code = outcome.status
        response.headers.update(outcome.headers)
        response.raw = BytesIO(outcome.body)
        response.request = request
        return response

    def close(self) -> None:
        self.remaining.clear()


@dataclass(slots=True, kw_only=True, frozen=True)
class Harness:
    downloader: HttpDownloader
    adapter: ScriptedAdapter
    waits: list[float]

    def fetch(self) -> bytes:
        return self.downloader.fetch("https://source.test/file", {"year": 2023})


def build_harness(*outcomes: Outcome) -> Harness:
    adapter = ScriptedAdapter(outcomes)
    session = requests.Session()
    session.mount("https://", adapter)
    waits: list[float] = []
    downloader = HttpDownloader(
        session=session, options=NetworkOptions(), sleep=waits.append
    )
    return Harness(downloader=downloader, adapter=adapter, waits=waits)


class TestTransientFailureRecovery:
    @pytest.fixture(
        params=[
            pytest.param(Reply(status=429), id="rate-limited"),
            pytest.param(Reply(status=500), id="server-error"),
            pytest.param(Reply(status=503), id="unavailable"),
            pytest.param(requests.ReadTimeout(), id="read-timeout"),
            pytest.param(requests.ConnectTimeout(), id="connect-timeout"),
            pytest.param(requests.ConnectionError(), id="connection-error"),
            pytest.param(requests.exceptions.ChunkedEncodingError(), id="broken-body"),
        ]
    )
    def harness(self, request: pytest.FixtureRequest) -> Harness:
        return build_harness(request.param, Reply())

    def test_returns_data_after_one_wait(self, harness: Harness) -> None:
        assert harness.fetch() == b"data"
        assert len(harness.adapter.sent) == 2
        assert harness.waits == [20.0]


class TestPersistentFailure:
    @pytest.fixture(
        params=[
            pytest.param((Reply(status=502), requests.HTTPError), id="server-error"),
            pytest.param((Reply(status=429), requests.HTTPError), id="rate-limited"),
            pytest.param((requests.ReadTimeout(), requests.Timeout), id="timeout"),
        ]
    )
    def scenario(
        self, request: pytest.FixtureRequest
    ) -> tuple[Harness, type[requests.RequestException]]:
        outcome, expected = request.param
        return build_harness(outcome, outcome, outcome, Reply()), expected

    def test_gives_up_after_three_tries_with_the_error(
        self, scenario: tuple[Harness, type[requests.RequestException]]
    ) -> None:
        harness, expected = scenario
        with pytest.raises(expected):
            harness.fetch()
        assert len(harness.adapter.sent) == 3
        assert harness.waits == [20.0, 60.0]
        assert sum(harness.waits) < 120


class TestPermanentFailure:
    @pytest.fixture(
        params=[
            pytest.param(400, id="bad-request"),
            pytest.param(403, id="forbidden"),
            pytest.param(404, id="not-found"),
        ]
    )
    def status(self, request: pytest.FixtureRequest) -> int:
        return request.param

    @pytest.fixture
    def harness(self, status: int) -> Harness:
        return build_harness(Reply(status=status), Reply())

    def test_raises_after_a_single_try(self, harness: Harness, status: int) -> None:
        with pytest.raises(requests.HTTPError) as caught:
            harness.fetch()
        assert caught.value.response is not None
        assert caught.value.response.status_code == status
        assert len(harness.adapter.sent) == 1
        assert harness.waits == []


class TestRetryAfter:
    @pytest.fixture(
        params=[
            pytest.param(("45", [45.0, 60.0]), id="longer-than-backoff"),
            pytest.param(("1", [20.0, 60.0]), id="shorter-than-backoff"),
            pytest.param(("90", [90.0, 25.0]), id="capped-by-total"),
            pytest.param(("3600", [115.0, 0.0]), id="far-beyond-total"),
            pytest.param(
                ("Wed, 21 Oct 2015 07:28:00 GMT", [20.0, 60.0]), id="http-date"
            ),
        ]
    )
    def scenario(self, request: pytest.FixtureRequest) -> tuple[Harness, list[float]]:
        header, waits = request.param
        limited = Reply(status=429, headers={"Retry-After": header})
        return build_harness(limited, limited, Reply()), waits

    def test_waits_as_asked_within_the_total(
        self, scenario: tuple[Harness, list[float]]
    ) -> None:
        harness, waits = scenario
        assert harness.fetch() == b"data"
        assert harness.waits == waits
