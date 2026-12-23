import random
from datetime import UTC, datetime, timedelta

import pytest
from pyproj import Transformer

from pygtfsrealtime.models import GPSEntry
from pygtfsrealtime.realtime.consolidation import consolidate_positions
from pygtfsrealtime.realtime.ingest import GPSIngester
from pygtfsrealtime.settings import FixedDevices, Latest, MatchingStrategy, Medoid, Settings

PROJECTION = "EPSG:32723"
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
BASE_LAT, BASE_LON = -22.9, -43.2
LOGGER = "pygtfsrealtime.realtime.consolidation"


def _at(dx_m: float = 0.0, dy_m: float = 0.0) -> tuple[float, float]:
    """(lat, lon) roughly dx_m east and dy_m north of the base point (Rio)."""
    return BASE_LAT + dy_m / 110_574, BASE_LON + dx_m / 102_500


def _row(
    vehicle_id: str = "V1",
    dx: float = 0.0,
    dy: float = 0.0,
    *,
    device_id: str | None = None,
    seconds: float = 0.0,
    **kwargs,
) -> GPSEntry:
    lat, lon = _at(dx, dy)
    return GPSEntry(
        vehicle_id=vehicle_id,
        latitude=lat,
        longitude=lon,
        datetime=T0 + timedelta(seconds=seconds),
        device_id=device_id,
        **kwargs,
    )


def _consolidate(rows, strategy, warned=None):
    return consolidate_positions(rows, strategy, PROJECTION, warned)


def _approx_at(dx: float, dy: float):
    lat, lon = _at(dx, dy)
    return pytest.approx(lat, abs=5e-5), pytest.approx(lon, abs=5e-5)


# --- settings -----------------------------------------------------------------


def test_default_consolidation_is_latest():
    assert isinstance(Settings().position_consolidation, Latest)


def test_settings_rejects_something_that_is_not_a_consolidation():
    with pytest.raises(TypeError):
        Settings(position_consolidation="medoid")  # type: ignore[arg-type]


def test_fixed_devices_requires_a_non_empty_mapping():
    with pytest.raises(TypeError):
        FixedDevices(devices={})


def test_fixed_devices_requires_string_ids():
    with pytest.raises(TypeError):
        FixedDevices(devices={"V1": 7})  # type: ignore[dict-item]


def test_medoid_replaces_invalid_values_with_defaults(caplog):
    with caplog.at_level("WARNING", logger="pygtfsrealtime.settings"):
        strategy = Medoid(outlier_radius=-1, center="x", min_share=2, min_devices=0)  # type: ignore[arg-type]
    assert strategy == Medoid()
    assert len(caplog.records) == 4


def test_gps_entry_device_id_defaults_to_none():
    assert _row().device_id is None
    assert _row(device_id="D1").device_id == "D1"


# --- Latest -------------------------------------------------------------------


def test_latest_keeps_the_newest_row_per_vehicle():
    rows = [
        _row("V1", seconds=10, device_id="A"),
        _row("V1", seconds=30, device_id="B"),
        _row("V1", seconds=20, device_id="C"),
        _row("V2", seconds=5, device_id="D"),
    ]
    result = _consolidate(rows, Latest())
    assert [(r.vehicle_id, r.device_id) for r in result] == [("V1", "B"), ("V2", "D")]


def test_latest_ties_go_to_the_last_row_in_the_feed():
    rows = [_row("V1", device_id="A"), _row("V1", device_id="B")]
    assert _consolidate(rows, Latest())[0].device_id == "B"


def test_latest_leaves_a_feed_without_duplicates_untouched():
    rows = [_row("V1"), _row("V2"), _row("V3")]
    assert _consolidate(rows, Latest()) == rows


def test_latest_tolerates_naive_and_aware_datetimes():
    naive = GPSEntry(
        vehicle_id="V1", latitude=-22.9, longitude=-43.2, datetime=datetime(2026, 1, 1)
    )
    assert len(_consolidate([naive, _row("V1")], Latest())) == 1


def test_latest_warns_once_per_vehicle(caplog):
    rows = [_row("V1"), _row("V1"), _row("V2"), _row("V2")]
    warned: set[str] = set()
    with caplog.at_level("WARNING", logger=LOGGER):
        _consolidate(rows, Latest(), warned)
        _consolidate(rows, Latest(), warned)
    assert len(caplog.records) == 1
    assert "2 vehicle_id(s)" in caplog.records[0].message


def test_latest_does_not_warn_without_duplicates(caplog):
    with caplog.at_level("WARNING", logger=LOGGER):
        _consolidate([_row("V1"), _row("V2")], Latest(), set())
    assert not caplog.records


# --- FixedDevices ---------------------------------------------------------------


def test_fixed_devices_keeps_only_the_mapped_device():
    rows = [_row("V1", device_id="A", seconds=50), _row("V1", device_id="B", seconds=10)]
    result = _consolidate(rows, FixedDevices(devices={"V1": "B"}))
    assert [r.device_id for r in result] == ["B"]


def test_fixed_devices_leaves_out_a_vehicle_that_is_not_mapped():
    rows = [_row("V1", device_id="A"), _row("V2", device_id="X")]
    result = _consolidate(rows, FixedDevices(devices={"V1": "A"}))
    assert [r.vehicle_id for r in result] == ["V1"]


def test_fixed_devices_leaves_out_a_vehicle_whose_device_is_silent():
    rows = [_row("V1", device_id="A"), _row("V1", device_id="B")]
    assert _consolidate(rows, FixedDevices(devices={"V1": "Z"})) == []


def test_fixed_devices_ignores_rows_without_a_device_id(caplog):
    rows = [_row("V1"), _row("V1", device_id="A")]
    warned: set[str] = set()
    with caplog.at_level("WARNING", logger=LOGGER):
        result = _consolidate(rows, FixedDevices(devices={"V1": "A"}), warned)
        _consolidate(rows, FixedDevices(devices={"V1": "A"}), warned)
    assert [r.device_id for r in result] == ["A"]
    assert len(caplog.records) == 1


def test_fixed_devices_newest_row_wins_when_the_device_reports_twice():
    rows = [
        _row("V1", device_id="A", dx=0, seconds=10),
        _row("V1", device_id="A", dx=500, seconds=20),
    ]
    result = _consolidate(rows, FixedDevices(devices={"V1": "A"}))
    assert result[0].longitude == pytest.approx(_at(500)[1], abs=5e-5)


# --- Medoid: outliers and centre --------------------------------------------------


def _cluster_and_outlier(**extra):
    kwargs = {"route_short_name": "L1", "direction_id": 0}
    cluster = [
        _row("V1", 0, 0, device_id="A", seconds=1, **kwargs),
        _row("V1", 20, 0, device_id="B", seconds=2, **kwargs),
        _row("V1", 0, 20, device_id="C", seconds=3, **kwargs),
        _row("V1", 20, 20, device_id="D", seconds=4, **kwargs),
    ]
    outlier = _row("V1", 4000, 0, device_id="E", seconds=9, **{**kwargs, **extra})
    return cluster, outlier


def test_medoid_discards_the_outlier_and_reports_the_mean_of_the_rest():
    cluster, outlier = _cluster_and_outlier()
    [result] = _consolidate([*cluster, outlier], Medoid())
    lat, lon = _approx_at(10, 10)
    assert result.latitude == lat
    assert result.longitude == lon
    assert result.device_id is None


def test_medoid_center_medoid_reports_a_real_device_position():
    cluster, outlier = _cluster_and_outlier()
    [result] = _consolidate([*cluster, outlier], Medoid(center="medoid"))
    device_positions = {(r.latitude, r.longitude): r.device_id for r in cluster}
    assert (result.latitude, result.longitude) in device_positions
    assert result.device_id == device_positions[(result.latitude, result.longitude)]


def test_medoid_ignores_the_labels_of_discarded_outliers():
    cluster, outlier = _cluster_and_outlier(route_short_name="L4", direction_id=1)
    [result] = _consolidate([*cluster, outlier], Medoid())
    assert (result.route_short_name, result.direction_id) == ("L1", 0)


def test_medoid_reports_the_fields_of_the_observation_closest_to_the_centre():
    # No vote: P3 sits on the mean, so its labels win even though P1 and P2 agree
    # with each other and outnumber it 2 to 1. Datetime, speed and bearing are
    # P3's as well (not the newest of the survivors).
    rows = [
        _row("V1", 0, 0, device_id="A", seconds=1, route_short_name="L1", direction_id=0),
        _row("V1", 60, 0, device_id="B", seconds=3, route_short_name="L1", direction_id=0),
        _row(
            "V1",
            30,
            0,
            device_id="C",
            seconds=2,
            route_short_name="L4",
            direction_id=1,
            speed=7.0,
            bearing=90,
        ),
    ]
    [result] = _consolidate(rows, Medoid())
    assert (result.route_short_name, result.direction_id) == ("L4", 1)
    assert (result.speed, result.bearing) == (7.0, 90)
    assert result.datetime == T0 + timedelta(seconds=2)  # C's, not the newest (B's)
    assert result.device_id is None  # the mean position is not any device's


def test_medoid_mean_takes_its_fields_from_the_row_closest_to_the_mean_not_the_medoid():
    # B and C tie as medoid (summed distance 110 m) and B wins as the newest. The
    # mean (32.5 m) is closest to C, so with center="mean" C's labels are reported.
    rows = [
        _row("V1", 0, 0, device_id="A", seconds=1, route_short_name="L1", direction_id=0),
        _row("V1", 10, 0, device_id="B", seconds=5, route_short_name="L1", direction_id=0),
        _row("V1", 20, 0, device_id="C", seconds=3, route_short_name="L4", direction_id=1),
        _row("V1", 100, 0, device_id="D", seconds=2, route_short_name="L1", direction_id=0),
    ]
    [by_mean] = _consolidate(rows, Medoid())
    [by_medoid] = _consolidate(rows, Medoid(center="medoid"))
    assert by_mean.route_short_name == "L4"
    assert (by_medoid.device_id, by_medoid.route_short_name) == ("B", "L1")


def test_medoid_center_medoid_reports_the_fields_of_the_medoid_row():
    rows = [
        _row("V1", 0, 0, device_id="A", seconds=1, route_short_name="L1", direction_id=0),
        _row("V1", 60, 0, device_id="B", seconds=2, route_short_name="L4", direction_id=1),
    ]
    [result] = _consolidate(rows, Medoid(center="medoid"))
    # the two rows tie for most central; the newest one is the medoid
    assert (result.device_id, result.route_short_name, result.datetime) == (
        "B",
        "L4",
        T0 + timedelta(seconds=2),
    )


def test_medoid_identical_positions_with_different_labels_do_not_depend_on_feed_order():
    a = _row("V1", 10, 10, device_id="A", seconds=1, route_short_name="L1", direction_id=0)
    b = _row("V1", 10, 10, device_id="B", seconds=2, route_short_name="L4", direction_id=1)
    for strategy in (Medoid(), Medoid(center="medoid")):
        [first] = _consolidate([a, b], strategy)
        [second] = _consolidate([b, a], strategy)
        assert first == second
        assert first.route_short_name == "L4"  # the newest of the tied rows


def test_medoid_takes_speed_and_bearing_from_the_survivor_closest_to_the_centre():
    rows = [
        _row("V1", 0, 0, device_id="A", speed=1.0, bearing=10),
        _row("V1", 30, 0, device_id="B", speed=2.0, bearing=20),
        _row("V1", 60, 0, device_id="C", speed=3.0, bearing=30),
    ]
    [result] = _consolidate(rows, Medoid())
    assert (result.speed, result.bearing) == (2.0, 20)


def test_medoid_identical_positions_round_trip_through_the_projection():
    rows = [_row("V1", 100, 50, device_id="A"), _row("V1", 100, 50, device_id="B")]
    [result] = _consolidate(rows, Medoid())
    lat, lon = _at(100, 50)
    assert result.latitude == pytest.approx(lat, abs=1e-9)
    assert result.longitude == pytest.approx(lon, abs=1e-9)


def test_medoid_result_does_not_depend_on_the_order_of_the_feed():
    cluster, outlier = _cluster_and_outlier()
    rows = [*cluster, outlier]
    expected = _consolidate(rows, Medoid())
    rng = random.Random(0)
    for _ in range(10):
        rng.shuffle(rows)
        assert _consolidate(rows, Medoid()) == expected


def test_medoid_needs_a_projection():
    with pytest.raises(TypeError):
        consolidate_positions([_row()], Medoid(), None)


# --- Medoid: min_devices / min_share ----------------------------------------------


def test_medoid_accepts_a_vehicle_with_a_single_row():
    [result] = _consolidate([_row("V1", 5, 5, device_id="A")], Medoid())
    assert (result.latitude, result.longitude) == _approx_at(5, 5)


def test_medoid_min_devices_leaves_out_vehicles_with_too_few_rows():
    rows = [_row("V1", device_id="A"), _row("V2", device_id="B"), _row("V2", 10, 0, device_id="C")]
    result = _consolidate(rows, Medoid(min_devices=2))
    assert [r.vehicle_id for r in result] == ["V2"]


def test_medoid_two_rows_that_agree_are_accepted():
    rows = [_row("V1", 0, 0, device_id="A"), _row("V1", 60, 0, device_id="B")]
    [result] = _consolidate(rows, Medoid())
    assert (result.latitude, result.longitude) == _approx_at(30, 0)


def test_medoid_two_rows_that_disagree_leave_the_vehicle_out():
    rows = [_row("V1", 0, 0, device_id="A"), _row("V1", 1000, 0, device_id="B")]
    assert _consolidate(rows, Medoid()) == []


def _three_agree_two_scatter():
    return [
        _row("V1", 0, 0, device_id="A", seconds=1),
        _row("V1", 10, 0, device_id="B", seconds=2),
        _row("V1", 20, 0, device_id="C", seconds=3),
        _row("V1", 3000, 0, device_id="D", seconds=4),
        _row("V1", 0, 3000, device_id="E", seconds=5),
    ]


def test_medoid_min_share_boundary_is_inclusive():
    assert len(_consolidate(_three_agree_two_scatter(), Medoid(min_share=0.6))) == 1


def test_medoid_min_share_just_above_the_boundary_rejects():
    assert _consolidate(_three_agree_two_scatter(), Medoid(min_share=0.61)) == []


def test_medoid_same_device_reporting_twice_counts_once():
    # Device A reports twice. Collapsed to its newest row there are 2 rows (A, B),
    # so min_devices=3 must leave the vehicle out; counted twice there would be 3.
    rows = [
        _row("V1", 0, 0, device_id="A", seconds=10),
        _row("V1", 2000, 0, device_id="A", seconds=1),
        _row("V1", 30, 0, device_id="B", seconds=5),
    ]
    assert _consolidate(rows, Medoid(min_devices=3)) == []
    [result] = _consolidate(rows, Medoid(min_devices=2))
    assert (result.latitude, result.longitude) == _approx_at(15, 0)


# --- Medoid: tie-breaks -----------------------------------------------------------


def test_medoid_tie_goes_to_the_newest_datetime():
    rows = [
        _row("V1", 0, 0, device_id="A", seconds=1),
        _row("V1", 60, 0, device_id="B", seconds=2),
    ]
    [result] = _consolidate(rows, Medoid(center="medoid"))
    assert result.device_id == "B"


def test_medoid_tie_on_datetime_goes_to_the_smaller_device_id():
    rows = [_row("V1", 0, 0, device_id="B"), _row("V1", 60, 0, device_id="A")]
    [result] = _consolidate(rows, Medoid(center="medoid"))
    assert result.device_id == "A"


def test_medoid_tie_with_a_missing_device_id_does_not_raise():
    rows = [_row("V1", 0, 0, device_id="A"), _row("V1", 60, 0)]
    [result] = _consolidate(rows, Medoid(center="medoid"))
    assert result.device_id is None


def test_medoid_perfect_duplicates_return_one_row():
    rows = [_row("V1", 5, 5), _row("V1", 5, 5)]
    [result] = _consolidate(rows, Medoid(center="medoid"))
    assert (result.latitude, result.longitude) == _approx_at(5, 5)


# --- through GPSIngester ----------------------------------------------------------


def _ingester(rows, strategy) -> GPSIngester:
    settings = Settings(
        trip_matching=MatchingStrategy(key="route_short_name,direction_id"),
        projection=PROJECTION,
        position_consolidation=strategy,
    )
    return GPSIngester(callback=lambda: rows, settings=settings)


def test_ingest_returns_one_report_per_vehicle_with_the_consolidated_position():
    cluster, outlier = _cluster_and_outlier()
    other = _row("V2", 300, 300, device_id="Z", route_short_name="L1", direction_id=0)

    vehicles = _ingester([*cluster, outlier, other], Medoid()).ingest()

    assert sorted(vehicles) == ["V1", "V2"]
    report = vehicles["V1"]
    assert (report.latitude, report.longitude) == _approx_at(10, 10)
    # the projected point agrees with the reported lat/lon
    x, y = Transformer.from_crs("EPSG:4326", PROJECTION, always_xy=True).transform(
        report.longitude, report.latitude
    )
    assert (report.point.x, report.point.y) == (
        pytest.approx(x, abs=1e-6),
        pytest.approx(y, abs=1e-6),
    )


def test_ingest_validates_before_consolidating():
    # The outlier row lacks direction_id, so validation drops it; the medoid
    # sees only the valid rows and keeps all of them.
    cluster, _ = _cluster_and_outlier()
    incomplete = _row("V1", 4000, 0, device_id="E", route_short_name="L1")
    vehicles = _ingester([*cluster, incomplete], Medoid(min_share=1.0)).ingest()
    assert (vehicles["V1"].latitude, vehicles["V1"].longitude) == _approx_at(10, 10)


def test_ingest_default_consolidation_keeps_the_newest_row():
    kwargs = {"route_short_name": "L1", "direction_id": 0}
    rows = [_row("V1", 0, 0, seconds=50, **kwargs), _row("V1", 500, 0, seconds=10, **kwargs)]
    vehicles = _ingester(rows, Latest()).ingest()
    assert vehicles["V1"].longitude == pytest.approx(_at(0)[1], abs=5e-5)
