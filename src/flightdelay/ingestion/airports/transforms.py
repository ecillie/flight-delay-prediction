import logging
from io import BytesIO

import pandas as pd
import pyarrow as pa

from flightdelay.storage.domain import BatchPair, Dataset
from flightdelay.storage.errors import DataValidationError
from flightdelay.storage.schemas import get_schemas

logger = logging.getLogger(__name__)


def prepare_airport_pair(payload: bytes, codes: tuple[str, ...]) -> BatchPair:
    names = {
        "iata_code": "airport_code",
        "icao_code": "icao_code",
        "name": "airport_name",
        "type": "type",
        "latitude_deg": "latitude",
        "longitude_deg": "longitude",
        "elevation_ft": "elevation_ft",
        "iso_country": "country",
        "iso_region": "region",
        "municipality": "municipality",
        "scheduled_service": "scheduled_service",
    }
    frame = pd.read_csv(
        BytesIO(payload), dtype={"iata_code": "string", "icao_code": "string"}
    )
    if not set(names).issubset(frame.columns):
        raise DataValidationError(dataset="airports", reason="source columns missing")
    frame["iata_code"] = frame["iata_code"].str.upper()
    frame = frame.loc[frame["iata_code"].isin(codes), list(names)].rename(columns=names)
    listed = set(frame["airport_code"])
    if unlisted := [code for code in codes if code not in listed]:
        logger.warning("Airport source does not list %s", ", ".join(unlisted))
    reference = pd.DataFrame({"airport_code": codes}).merge(
        frame, on="airport_code", how="left", validate="one_to_one"
    )
    schema = get_schemas(Dataset.AIRPORTS).raw
    table = pa.Table.from_pandas(reference, schema=schema, preserve_index=False)
    return BatchPair(raw=table, cleaned=table)


def append_airport_rows(stored: pa.Table, added: BatchPair) -> BatchPair:
    kept = stored.cast(added.cleaned.schema)
    table = pa.concat_tables([kept, added.cleaned]).combine_chunks()
    return BatchPair(raw=table, cleaned=table)
