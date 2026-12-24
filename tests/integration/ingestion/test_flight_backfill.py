import re
import zipfile
from dataclasses import dataclass, field, replace
from io import BytesIO

import pandas as pd
import pytest
import requests

from flightdelay.ingestion.common.domain import RequestParams
from flightdelay.ingestion.common.run import Month, RunReport
from flightdelay.ingestion.on_time.backfill import collect_missing_flights
from flightdelay.storage.store import Store

JANUARY = Month(year=2023, month=1)
FEBRUARY = Month(year=2023, month=2)
MARCH = Month(year=2023, month=3)
QUARTER = (JANUARY, FEBRUARY, MARCH)
LABELS = ("flights/2023-01", "flights/2023-02", "flights/2023-03")


@dataclass(slots=True, kw_only=True, frozen=True)
class MonthArchives:
    reporting: bytes
    marketing: bytes


type Outcome = MonthArchives | bytes | BaseException


@dataclass(slots=True, kw_only=True, frozen=True)
class MonthlyDownloader:
    outcomes: dict[Month, Outcome]
    requested: list[Month] = field(default_factory=list)

    def fetch(self, url: str, params: RequestParams | None = None) -> bytes:
        match = re.search(r"_([0-9]{4})_([0-9]{1,2})\.zip$", url)
        assert match is not None
        month = Month(year=int(match[1]), month=int(match[2]))
        marketing = "Marketing_Carrier" in url
        if marketing:
            self.requested.append(month)
        outcome = self.outcomes[month]
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, bytes):
            return outcome
        return outcome.marketing if marketing else outcome.reporting


def create_archive(frame: pd.DataFrame, month: Month) -> bytes:
    monthly = frame.assign(Year=month.year, Month=month.month, FlightDate=f"{month}-01")
    stream = BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("flights.csv", monthly.to_csv(index=False))
    return stream.getvalue()


def create_http_error(status: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} from source", response=response)


@pytest.fixture
def archives(
    reporting_flight_frame: pd.DataFrame, marketing_frame: pd.DataFrame
) -> dict[Month, Outcome]:
    return {
        month: MonthArchives(
            reporting=create_archive(reporting_flight_frame, month),
            marketing=create_archive(marketing_frame, month),
        )
        for month in QUARTER
    }


@pytest.fixture
def downloader(archives: dict[Month, Outcome]) -> MonthlyDownloader:
    return MonthlyDownloader(outcomes=archives)


class TestCollectMissingFlights:
    def test_collects_every_missing_month(
        self, store: Store, downloader: MonthlyDownloader
    ) -> None:
        report = collect_missing_flights(store, downloader, QUARTER)
        assert report == RunReport(collected=LABELS)
        assert downloader.requested == list(QUARTER)

    @pytest.fixture
    def stored_february(self, store: Store, archives: dict[Month, Outcome]) -> Store:
        collect_missing_flights(
            store, MonthlyDownloader(outcomes=archives), (FEBRUARY,)
        )
        return store

    def test_stored_month_is_not_requested(
        self, stored_february: Store, downloader: MonthlyDownloader
    ) -> None:
        report = collect_missing_flights(stored_february, downloader, QUARTER)
        assert report.already_complete == ("flights/2023-02",)
        assert report.collected == ("flights/2023-01", "flights/2023-03")
        assert downloader.requested == [JANUARY, MARCH]

    @pytest.fixture
    def unpublished_downloader(
        self, downloader: MonthlyDownloader
    ) -> MonthlyDownloader:
        outcomes = downloader.outcomes | {FEBRUARY: create_http_error(404)}
        return replace(downloader, outcomes=outcomes)

    def test_not_found_is_not_published_and_later_months_are_tried(
        self, store: Store, unpublished_downloader: MonthlyDownloader
    ) -> None:
        report = collect_missing_flights(store, unpublished_downloader, QUARTER)
        assert report.not_published == ("flights/2023-02",)
        assert report.collected == ("flights/2023-01", "flights/2023-03")
        assert not report.has_failures

    @pytest.mark.parametrize(
        ("outcome", "reason"),
        [
            pytest.param(create_http_error(500), "HTTPError: 500", id="server"),
            pytest.param(create_http_error(403), "HTTPError: 403", id="client"),
            pytest.param(
                requests.ConnectionError("unreachable"),
                "ConnectionError: unreachable",
                id="connection",
            ),
            pytest.param(b"not a zip", "BadZipFile", id="damaged-archive"),
            pytest.param(OSError("disk full"), "OSError: disk full", id="disk"),
        ],
    )
    def test_failed_month_is_reported_and_later_months_are_collected(
        self,
        store: Store,
        downloader: MonthlyDownloader,
        outcome: Outcome,
        reason: str,
    ) -> None:
        failing = replace(
            downloader, outcomes=downloader.outcomes | {FEBRUARY: outcome}
        )
        report = collect_missing_flights(store, failing, QUARTER)
        assert report.collected == ("flights/2023-01", "flights/2023-03")
        assert [failure.label for failure in report.failed] == ["flights/2023-02"]
        assert report.failed[0].reason.startswith(reason)

    @pytest.fixture
    def mismatched_downloader(self, downloader: MonthlyDownloader) -> MonthlyDownloader:
        outcomes = downloader.outcomes | {FEBRUARY: downloader.outcomes[MARCH]}
        return replace(downloader, outcomes=outcomes)

    def test_invalid_data_is_reported_as_failed(
        self, store: Store, mismatched_downloader: MonthlyDownloader
    ) -> None:
        report = collect_missing_flights(store, mismatched_downloader, QUARTER)
        assert report.collected == ("flights/2023-01", "flights/2023-03")
        assert report.failed[0].reason.startswith("DataValidationError")

    @pytest.fixture
    def guarded_store(self, store: Store) -> Store:
        return replace(store, options=replace(store.options, max_stage_bytes=1))

    def test_size_guard_is_reported_for_every_month(
        self, guarded_store: Store, downloader: MonthlyDownloader
    ) -> None:
        report = collect_missing_flights(guarded_store, downloader, QUARTER)
        assert tuple(failure.label for failure in report.failed) == LABELS
        assert all(
            failure.reason.startswith("StorageSpaceError") for failure in report.failed
        )
        assert downloader.requested == list(QUARTER)

    @pytest.fixture
    def interrupted_store(self, store: Store, downloader: MonthlyDownloader) -> Store:
        outcomes = downloader.outcomes | {FEBRUARY: KeyboardInterrupt()}
        with pytest.raises(KeyboardInterrupt):
            collect_missing_flights(
                store, MonthlyDownloader(outcomes=outcomes), QUARTER
            )
        return store

    def test_rerun_requests_only_unfinished_months(
        self, interrupted_store: Store, downloader: MonthlyDownloader
    ) -> None:
        report = collect_missing_flights(interrupted_store, downloader, QUARTER)
        assert report.already_complete == ("flights/2023-01",)
        assert report.collected == ("flights/2023-02", "flights/2023-03")
        assert downloader.requested == [FEBRUARY, MARCH]
