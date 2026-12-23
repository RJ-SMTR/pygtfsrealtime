"""Reduce several GPSEntry rows that share one `vehicle_id` to a single row.

Runs inside `GPSIngester.ingest()`, after validation and before projection and
trip matching, so everything downstream still sees exactly one report per
vehicle. The strategies themselves are plain configuration objects in
`pygtfsrealtime.settings` (`Latest`, `FixedDevices`, `Medoid`); this module is
where they are applied.

Every strategy either returns one row for a vehicle or leaves the vehicle out
of the cycle - there is no fallback from one criterion to another.
"""

import logging
from functools import lru_cache
from math import hypot

from pyproj import Transformer

from pygtfsrealtime.models import GPSEntry
from pygtfsrealtime.settings import FixedDevices, Latest, Medoid, PositionConsolidation

logger = logging.getLogger(__name__)

# Summed distances are rounded to this many decimals (metres) before being
# compared, so rows that are equally central up to floating-point noise tie
# properly instead of being separated by the order they were summed in.
_SUM_DECIMALS = 6

_NO_DEVICE_ID_WARNING = "__fixed_devices_without_device_id__"


def consolidate_positions(
    entries: list[GPSEntry],
    strategy: PositionConsolidation,
    projection: str | None,
    warned: set[str] | None = None,
) -> list[GPSEntry]:
    """Reduce `entries` to at most one row per `vehicle_id`.

    Args:
        entries: this cycle's validated GPS rows.
        strategy: how to combine rows sharing a `vehicle_id`.
        projection: UTM CRS used for metre-based distances; only `Medoid`
            needs it.
        warned: vehicle_ids already warned about, shared across cycles by the
            caller so a warning is not repeated every cycle. None disables
            the warnings.

    Returns:
        One row per surviving vehicle, in the order vehicles first appear.

    Raises:
        TypeError: if `strategy` is not a known consolidation, or `Medoid` is
            used without a projection.
    """
    groups: dict[str, list[GPSEntry]] = {}
    for entry in entries:
        groups.setdefault(entry.vehicle_id, []).append(entry)

    match strategy:
        case Latest():
            _warn_about_duplicates(groups, warned)
            return [_newest(rows) for rows in groups.values()]
        case FixedDevices():
            return _fixed_devices(groups, strategy, warned)
        case Medoid():
            if projection is None:
                raise TypeError(
                    "Medoid consolidation needs settings.projection to measure distances in "
                    'metres - pass a UTM CRS, e.g. Settings(projection="EPSG:32723").'
                )
            forward, inverse = _transformers(projection)
            consolidated = (_medoid(rows, strategy, forward, inverse) for rows in groups.values())
            return [entry for entry in consolidated if entry is not None]
        case _:
            raise TypeError(f"Unknown position consolidation: {strategy!r}")


def _timestamp(entry: GPSEntry) -> float:
    """Seconds since the epoch. Compared instead of the datetimes themselves so
    a feed mixing naive and aware values cannot raise during a comparison.
    """
    return entry.datetime.timestamp()


def _newest(rows: list[GPSEntry]) -> GPSEntry:
    """The row with the newest datetime; among equals, the last one in the feed."""
    best = rows[0]
    for row in rows[1:]:
        if _timestamp(row) >= _timestamp(best):
            best = row
    return best


def _warn_about_duplicates(groups: dict[str, list[GPSEntry]], warned: set[str] | None) -> None:
    """One warning per cycle listing vehicles not warned about before - only for
    `Latest`, the one strategy that silently discards data.
    """
    if warned is None:
        return
    duplicated = [vid for vid, rows in groups.items() if len(rows) > 1 and vid not in warned]
    if not duplicated:
        return
    warned.update(duplicated)
    logger.warning(
        "%d vehicle_id(s) reported several rows in one cycle (e.g. %s); keeping the newest row "
        "of each (Latest). Set Settings.position_consolidation to choose how rows are combined.",
        len(duplicated),
        ", ".join(duplicated[:5]),
    )


def _fixed_devices(
    groups: dict[str, list[GPSEntry]], strategy: FixedDevices, warned: set[str] | None
) -> list[GPSEntry]:
    if warned is not None and _NO_DEVICE_ID_WARNING not in warned:
        if any(row.device_id is None for rows in groups.values() for row in rows):
            warned.add(_NO_DEVICE_ID_WARNING)
            logger.warning(
                "FixedDevices only matches rows carrying GPSEntry.device_id, but some rows "
                "have none; those rows are ignored."
            )
    result = []
    for vehicle_id, rows in groups.items():
        device_id = strategy.devices.get(vehicle_id)
        if device_id is None:
            continue
        mine = [row for row in rows if row.device_id == device_id]
        if mine:
            result.append(_newest(mine))
    return result


@lru_cache(maxsize=4)
def _transformers(projection: str) -> tuple[Transformer, Transformer]:
    forward = Transformer.from_crs("EPSG:4326", projection, always_xy=True)
    inverse = Transformer.from_crs(projection, "EPSG:4326", always_xy=True)
    return forward, inverse


def _collapse_same_device(rows: list[GPSEntry]) -> list[GPSEntry]:
    """Keep only the newest row of each device, so a device reporting twice does
    not count as two independent votes. Rows without a device_id are kept as is.
    """
    newest: dict[str, GPSEntry] = {}
    result: list[GPSEntry | str] = []
    for row in rows:
        if row.device_id is None:
            result.append(row)
        elif row.device_id not in newest:
            newest[row.device_id] = row
            result.append(row.device_id)
        elif _timestamp(row) >= _timestamp(newest[row.device_id]):
            newest[row.device_id] = row
    return [newest[item] if isinstance(item, str) else item for item in result]


def _medoid(
    rows: list[GPSEntry], strategy: Medoid, forward: Transformer, inverse: Transformer
) -> GPSEntry | None:
    rows = _collapse_same_device(rows)
    n = len(rows)
    if n < strategy.min_devices:
        return None

    xs, ys = forward.transform([r.longitude for r in rows], [r.latitude for r in rows])

    def distance(i: int, j: int) -> float:
        return hypot(xs[i] - xs[j], ys[i] - ys[j])

    # Most central row. Ties: newest datetime, then smaller device_id (a missing one
    # sorts first), then feed order - so the outcome never depends on dict/set order.
    medoid = min(
        range(n),
        key=lambda i: (
            round(sum(distance(i, j) for j in range(n)), _SUM_DECIMALS),
            -_timestamp(rows[i]),
            rows[i].device_id or "",
            i,
        ),
    )
    kept = [i for i in range(n) if distance(i, medoid) <= strategy.outlier_radius]
    if len(kept) / n < strategy.min_share:
        return None

    if strategy.center == "medoid":
        chosen = medoid
        cx, cy = xs[medoid], ys[medoid]
        latitude, longitude = rows[medoid].latitude, rows[medoid].longitude
    else:
        cx = sum(xs[i] for i in kept) / len(kept)
        cy = sum(ys[i] for i in kept) / len(kept)
        longitude, latitude = inverse.transform(cx, cy)
        # The mean is not a position any device reported, so the observation that
        # stands for it is the surviving row closest to it. Same tie-break as the
        # medoid, so identical positions never leave the result to feed order.
        chosen = min(
            kept,
            key=lambda i: (
                round(hypot(xs[i] - cx, ys[i] - cy), _SUM_DECIMALS),
                -_timestamp(rows[i]),
                rows[i].device_id or "",
                i,
            ),
        )

    # Everything but the position comes from that single observation - no vote -
    # so route, direction, speed, bearing and datetime are always what one device
    # reported together. A synthesized (mean) position carries no device_id.
    row = rows[chosen]
    return GPSEntry(
        vehicle_id=row.vehicle_id,
        latitude=latitude,
        longitude=longitude,
        datetime=row.datetime,
        route_short_name=row.route_short_name,
        direction_id=row.direction_id,
        route_id=row.route_id,
        trip_id=row.trip_id,
        route_long_name=row.route_long_name,
        speed=row.speed,
        bearing=row.bearing,
        device_id=row.device_id if strategy.center == "medoid" else None,
    )
