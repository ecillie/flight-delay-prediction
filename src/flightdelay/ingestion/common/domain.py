import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import requests

type RequestParams = Mapping[str, str | int | float]
type Sleep = Callable[[float], None]


@dataclass(slots=True, kw_only=True, frozen=True)
class NetworkOptions:
    timeout_seconds: float = 120.0
    retry_waits_seconds: tuple[float, ...] = (20.0, 60.0)
    max_total_wait_seconds: float = 115.0
    bts_url: str = "https://www.transtats.bts.gov/PREZIP"
    airports_url: str = "https://davidmegginson.github.io/ourairports-data/airports.csv"
    weather_url: str = "https://archive-api.open-meteo.com/v1/archive"


@runtime_checkable
class Downloader(Protocol):
    def fetch(self, url: str, params: RequestParams | None = None) -> bytes: ...


def is_transient(error: requests.RequestException) -> bool:
    if isinstance(
        error,
        requests.ConnectionError
        | requests.Timeout
        | requests.exceptions.ChunkedEncodingError,
    ):
        return True
    if error.response is None:
        return False
    status = error.response.status_code
    return status == requests.codes.too_many_requests or status >= 500


def read_retry_after_seconds(error: requests.RequestException) -> float:
    if error.response is None:
        return 0.0
    header = error.response.headers.get("Retry-After", "").strip()
    return float(header) if header.isdecimal() else 0.0


@dataclass(slots=True, kw_only=True, frozen=True)
class HttpDownloader:
    session: requests.Session
    options: NetworkOptions
    sleep: Sleep = time.sleep

    def fetch(self, url: str, params: RequestParams | None = None) -> bytes:
        outcome = self.attempt_fetch(url, params)
        budget = self.options.max_total_wait_seconds
        for backoff in self.options.retry_waits_seconds:
            if isinstance(outcome, bytes) or not is_transient(outcome):
                break
            wait = min(max(backoff, read_retry_after_seconds(outcome)), budget)
            self.sleep(wait)
            budget -= wait
            outcome = self.attempt_fetch(url, params)
        if isinstance(outcome, requests.RequestException):
            raise outcome
        return outcome

    def attempt_fetch(
        self, url: str, params: RequestParams | None
    ) -> bytes | requests.RequestException:
        try:
            with self.session.get(
                url, params=params, timeout=self.options.timeout_seconds
            ) as response:
                response.raise_for_status()
                return response.content
        except requests.RequestException as error:
            return error
