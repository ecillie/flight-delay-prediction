"""The month range, weather years and outcome report of one collection run."""

import re
from dataclasses import asdict, dataclass
from datetime import date

from flightdelay.storage.domain import Partition


@dataclass(slots=True, kw_only=True, frozen=True, order=True)
class Month:
    year: int
    month: int

    @property
    def ordinal(self) -> int:
        return self.year * 12 + self.month - 1

    def __str__(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"


@dataclass(slots=True, kw_only=True, frozen=True)
class RunOptions:
    first_month: Month = Month(year=2023, month=1)


class RunRangeError(ValueError):
    pass


class MalformedMonthError(RunRangeError):
    def __init__(self, *, text: str) -> None:
        self.text = text
        super().__init__(f"Invalid month {text!r}: expected YYYY-MM, such as 2023-01")


class ReversedRangeError(RunRangeError):
    def __init__(self, *, start: Month, end: Month) -> None:
        self.start = start
        self.end = end
        super().__init__(f"Start month {start} is after end month {end}")


@dataclass(slots=True, kw_only=True, frozen=True)
class RunRange:
    start: Month
    end: Month
    current_year: int

    @property
    def months(self) -> tuple[Month, ...]:
        return tuple(map(create_month, range(self.start.ordinal, self.end.ordinal + 1)))

    @property
    def weather_years(self) -> tuple[int, ...]:
        after_last = min(self.end.year, self.current_year) + 1
        return tuple(range(self.start.year, after_last))

    @property
    def skipped_years(self) -> tuple[int, ...]:
        first = max(self.start.year, self.current_year + 1)
        return tuple(range(first, self.end.year + 1))


@dataclass(slots=True, kw_only=True, frozen=True)
class Failure:
    label: str
    reason: str


@dataclass(slots=True, kw_only=True, frozen=True)
class RunReport:
    collected: tuple[str, ...] = ()
    already_complete: tuple[str, ...] = ()
    not_published: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    failed: tuple[Failure, ...] = ()

    @property
    def has_failures(self) -> bool:
        return bool(self.failed)

    @property
    def as_dict(self) -> dict[str, object]:
        return asdict(self)

    def combine(self, other: RunReport) -> RunReport:
        return RunReport(
            collected=self.collected + other.collected,
            already_complete=self.already_complete + other.already_complete,
            not_published=self.not_published + other.not_published,
            skipped=self.skipped + other.skipped,
            failed=self.failed + other.failed,
        )


def create_month(ordinal: int) -> Month:
    year, offset = divmod(ordinal, 12)
    return Month(year=year, month=offset + 1)


def parse_month(text: str) -> Month:
    match = re.fullmatch(r"([0-9]{4})-(0[1-9]|1[0-2])", text)
    if match is None:
        raise MalformedMonthError(text=text)
    return Month(year=int(match[1]), month=int(match[2]))


def create_run_range(
    start: str | None,
    end: str | None,
    today: date,
    *,
    options: RunOptions | None = None,
) -> RunRange:
    settings = options if options is not None else RunOptions()
    current = Month(year=today.year, month=today.month)
    first = settings.first_month if start is None else parse_month(start)
    last = create_month(current.ordinal - 1) if end is None else parse_month(end)
    if first > last:
        raise ReversedRangeError(start=first, end=last)
    return RunRange(start=first, end=last, current_year=today.year)


def format_label(partition: Partition) -> str:
    return f"{partition.dataset}/{partition.key}"
