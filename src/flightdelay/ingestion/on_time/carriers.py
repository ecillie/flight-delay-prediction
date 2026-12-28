"""Which airlines filed the BTS reporting-carrier file in each year."""

from collections.abc import Mapping
from dataclasses import dataclass, field


class UnknownReportingYearError(Exception):
    def __init__(self, *, year: int, known: tuple[int, ...]) -> None:
        listed = ", ".join(map(str, known))
        super().__init__(
            f"no list of reporting airlines for {year}; the table has {listed}"
        )
        self.year = year
        self.known = known


def build_reporting_carriers() -> dict[int, frozenset[str]]:
    through_2024 = frozenset(
        {"9E", "AA", "AS", "B6", "DL", "F9", "G4", "HA"}
        | {"MQ", "NK", "OH", "OO", "UA", "WN", "YX"}
    )
    return {
        2023: through_2024,
        2024: through_2024,
        2025: through_2024 - {"9E"},
        2026: through_2024 - {"9E", "HA"},
    }


@dataclass(slots=True, kw_only=True, frozen=True)
class CarrierOptions:
    reporting_by_year: Mapping[int, frozenset[str]] = field(
        default_factory=build_reporting_carriers
    )
    filled_columns: tuple[tuple[str, str], ...] = (
        ("Reporting_Airline", "Operating_Airline"),
        ("DOT_ID_Reporting_Airline", "DOT_ID_Operating_Airline"),
        ("IATA_CODE_Reporting_Airline", "IATA_Code_Operating_Airline"),
        ("Flight_Number_Reporting_Airline", "Flight_Number_Operating_Airline"),
    )


def find_year_violation(
    year: int, options: CarrierOptions
) -> UnknownReportingYearError | None:
    if year in options.reporting_by_year:
        return None
    return UnknownReportingYearError(
        year=year, known=tuple(sorted(options.reporting_by_year))
    )
