from collections.abc import Generator

import pyarrow as pa

from flightdelay.storage.domain import BatchPair


def frame_pairs(
    raw: pa.Table, cleaned: pa.Table, batch_rows: int
) -> Generator[BatchPair]:
    for start in range(0, raw.num_rows, batch_rows):
        yield BatchPair(
            raw=raw.slice(start, batch_rows), cleaned=cleaned.slice(start, batch_rows)
        )
