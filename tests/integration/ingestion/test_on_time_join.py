import zipfile
from dataclasses import dataclass
from io import BytesIO

import pandas as pd
import pytest

from flightdelay.ingestion.on_time.transforms import (
    JoinOptions,
    MarketingJoin,
    flight_csv_frames,
    prepare_flight_batches,
    read_marketing_join,
)
from flightdelay.storage.domain import Partition
from flightdelay.storage.errors import DataValidationError
from flightdelay.storage.schemas import flight_source_schema
from flightdelay.storage.store import Store


@dataclass(slots=True, kw_only=True, frozen=True)
class MonthPayloads:
    reporting: bytes
    marketing: bytes


def zip_csv(frame: pd.DataFrame) -> bytes:
    stream = BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("month.csv", frame.to_csv(index=False))
    return stream.getvalue()


def marketing_only_names() -> list[str]:
    reporting = set(flight_source_schema().names)
    return [
        name
        for name in flight_source_schema(marketing=True).names
        if name not in reporting
    ]


@pytest.fixture
def reporting_frame(flight_frame: pd.DataFrame) -> pd.DataFrame:
    frame = flight_frame.copy()
    frame["Reporting_Airline"] = ["9E", "OH", "OO"]
    frame["Flight_Number_Reporting_Airline"] = [11, 22, 33]
    return frame


@pytest.fixture
def marketing_rows(reporting_frame: pd.DataFrame) -> pd.DataFrame:
    frame = reporting_frame.reindex(columns=flight_source_schema(marketing=True).names)
    for name, kind in zip(
        flight_source_schema(marketing=True).names,
        flight_source_schema(marketing=True).types,
    ):
        if name in marketing_only_names():
            frame[name] = [7, 8, 9] if str(kind) == "int64" else ["a", "b", "c"]
    frame["Operating_Airline"] = reporting_frame["Reporting_Airline"]
    frame["Flight_Number_Operating_Airline"] = reporting_frame[
        "Flight_Number_Reporting_Airline"
    ]
    frame["Distance"] = [999.0] * 3
    extra = frame.iloc[[0]].assign(Origin="LAX")
    return pd.concat([extra, frame.iloc[::-1]], ignore_index=True)


@pytest.fixture
def payloads(
    reporting_frame: pd.DataFrame, marketing_rows: pd.DataFrame
) -> MonthPayloads:
    spaced = marketing_rows.rename(columns={"Operating_Airline": "Operating_Airline "})
    return MonthPayloads(reporting=zip_csv(reporting_frame), marketing=zip_csv(spaced))


@pytest.fixture
def unmatched_payloads(
    reporting_frame: pd.DataFrame, marketing_rows: pd.DataFrame
) -> MonthPayloads:
    kept = marketing_rows[marketing_rows["Operating_Airline"] != "OH"]
    return MonthPayloads(reporting=zip_csv(reporting_frame), marketing=zip_csv(kept))


@pytest.fixture
def duplicated_marketing(marketing_rows: pd.DataFrame) -> bytes:
    return zip_csv(pd.concat([marketing_rows, marketing_rows.iloc[[0]]]))


@pytest.fixture
def lenient_join(unmatched_payloads: MonthPayloads) -> MarketingJoin:
    return read_marketing_join(
        flight_csv_frames(unmatched_payloads.marketing, 2),
        options=JoinOptions(max_unmatched_share=0.5),
    )


class TestMarketingJoin:
    def join_all(self, join: MarketingJoin, payload: bytes) -> pd.DataFrame:
        return pd.concat(join.join_frames(flight_csv_frames(payload, 2)))

    def test_keeps_reporting_rows_and_fills_marketing_columns(
        self, payloads: MonthPayloads
    ) -> None:
        join = read_marketing_join(flight_csv_frames(payloads.marketing, 2))
        joined = self.join_all(join, payloads.reporting)
        source = pd.concat(flight_csv_frames(payloads.reporting, 2))
        pd.testing.assert_frame_equal(joined[source.columns], source)
        assert len(marketing_only_names()) == 14
        assert joined[marketing_only_names()].notna().all().all()
        assert joined["DOT_ID_Marketing_Airline"].tolist() == [7, 8, 9]
        assert joined["Duplicate"].tolist() == ["a", "b", "c"]
        assert (join.unmatched_rows, join.total_rows) == (0, 3)

    def test_holds_only_copied_columns(self, payloads: MonthPayloads) -> None:
        join = read_marketing_join(flight_csv_frames(payloads.marketing, 2))
        assert list(join.lookup.columns) == marketing_only_names()

    def test_leaves_unmatched_rows_empty(
        self, lenient_join: MarketingJoin, unmatched_payloads: MonthPayloads
    ) -> None:
        joined = self.join_all(lenient_join, unmatched_payloads.reporting)
        empty = joined[marketing_only_names()].isna()
        assert empty.all(axis=1).tolist() == [False, True, False]
        assert empty.any(axis=1).tolist() == [False, True, False]
        assert (lenient_join.unmatched_rows, lenient_join.total_rows) == (1, 3)

    def test_fails_above_default_limit(self, unmatched_payloads: MonthPayloads) -> None:
        join = read_marketing_join(flight_csv_frames(unmatched_payloads.marketing, 2))
        with pytest.raises(DataValidationError, match="1 of 3 rows"):
            self.join_all(join, unmatched_payloads.reporting)

    def test_rejects_duplicated_match_key(self, duplicated_marketing: bytes) -> None:
        with pytest.raises(DataValidationError, match="duplicated match key"):
            read_marketing_join(flight_csv_frames(duplicated_marketing, 2))

    def test_rejects_marketing_file_without_columns(
        self, payloads: MonthPayloads
    ) -> None:
        with pytest.raises(DataValidationError, match="lacks required columns"):
            read_marketing_join(flight_csv_frames(payloads.reporting, 2))

    def test_publishes_joined_batches(
        self, store: Store, flight_partition: Partition, payloads: MonthPayloads
    ) -> None:
        join = read_marketing_join(flight_csv_frames(payloads.marketing, 2))
        frames = join.join_frames(flight_csv_frames(payloads.reporting, 2))
        record = store.publish(
            flight_partition,
            prepare_flight_batches(frames, flight_partition),
            provenance={"source": "test"},
        )
        assert record.rows == 3

    def test_publishes_nothing_above_limit(
        self,
        store: Store,
        flight_partition: Partition,
        unmatched_payloads: MonthPayloads,
    ) -> None:
        join = read_marketing_join(flight_csv_frames(unmatched_payloads.marketing, 2))
        frames = join.join_frames(flight_csv_frames(unmatched_payloads.reporting, 2))
        with pytest.raises(DataValidationError, match="no marketing match"):
            store.publish(
                flight_partition,
                prepare_flight_batches(frames, flight_partition),
                provenance={"source": "test"},
            )
        assert store.manifest.get(flight_partition) is None
