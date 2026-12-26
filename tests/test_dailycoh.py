import csv
import json
from itertools import combinations

import cv2
import numpy as np
import pytest
import rasterio
from rasterio.rpc import RPC

from dailycoh import analyse, geometry, slc, stack
from dailycoh.coherence import coherence, offset

RNG = np.random.default_rng(7)


def echoes(shape=(320, 384), looks=1):
    """Fully developed speckle, slightly smooth like a real image that is sampled finer than its resolution."""
    parts = [cv2.GaussianBlur(RNG.normal(size=shape).astype(np.float32), (0, 0), 0.8) for _ in range(2)]
    return parts[0] + 1j * parts[1]


def mix(a, gamma):
    return gamma * a + np.sqrt(1 - gamma**2) * echoes(a.shape)


@pytest.mark.parametrize("gamma", [1.0, 0.8, 0.5])
def test_known_coherence_comes_back(gamma):
    a = echoes()
    assert np.median(coherence(a, mix(a, gamma))[32:-32, 32:-32]) == pytest.approx(gamma, abs=0.05)


def test_unrelated_images_stay_low():
    assert np.median(coherence(echoes(), echoes())[32:-32, 32:-32]) < 0.25


def test_fringes_of_a_slope_do_not_lower_the_coherence():
    a = echoes()
    r, c = np.mgrid[0 : a.shape[0], 0 : a.shape[1]]
    ramp = np.exp(2j * np.pi * (0.083 * r - 0.121 * c)).astype(np.complex64)
    assert np.median(coherence(a, a * ramp)[32:-32, 32:-32]) > 0.97


def test_a_changed_patch_is_found_where_it_is():
    a = echoes((384, 384))
    b = a.copy()
    b[160:224, 160:224] = echoes((64, 64))
    g = coherence(a, b)
    assert np.median(g[172:212, 172:212]) < 0.35
    assert np.median(g[40:120, 40:120]) > 0.97


@pytest.mark.parametrize("shift", [(0.0, 0.0), (3.0, -2.0), (0.4, 1.3)])
def test_shift_is_measured(shift):
    big = cv2.GaussianBlur(RNG.gamma(1.0, size=(320, 320)).astype(np.float32), (0, 0), 1.2)
    r, c = np.mgrid[0:320, 0:320].astype(np.float32)
    moved = cv2.remap(big, c - shift[1], r - shift[0], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    dr, dc, quality = offset(big[32:288, 32:288], moved[32:288, 32:288])
    assert (dr, dc) == (pytest.approx(shift[0], abs=0.1), pytest.approx(shift[1], abs=0.1))
    assert quality > 20


def test_resample_undoes_a_shift():
    a = echoes((128, 128))
    b = stack.resample(np.roll(a, (2, -3), (0, 1)), np.full((128, 128), 2, np.float32), np.full((128, 128), -3, np.float32))
    assert np.abs(b - a)[8:-8, 8:-8].max() < 1e-3


def test_high_ground_shifts_more_than_low_ground():
    rows, cols = np.mgrid[0:256, 0:256].astype(np.float32)
    height = np.where(rows > 128, 1000.0, 0.0).astype(np.float32)
    dr, dc = geometry.shift_field((rows, cols), (rows + 0.004 * height, cols + 1), (256, 256))
    big = geometry.enlarge(dr, (256, 256))
    assert big[20, 100] == pytest.approx(0, abs=0.05)
    assert big[230, 100] == pytest.approx(4, abs=0.05)
    assert np.allclose(dc, 1, atol=1e-3)


def test_layover_is_where_the_row_number_runs_backwards():
    x = np.arange(200, dtype=np.float32)
    rows = 5 * x
    rows[80:110] = 5 * 80 - 3 * (x[80:110] - 80)
    rows[110:] = rows[109] + 5 * (x[110:] - 109)
    rows = np.repeat(rows[None], 60, 0)
    cols = np.repeat(np.arange(60, 0, -1, dtype=np.float32)[:, None], 200, 1)
    found = geometry.layover(rows, cols, 10)
    assert found[30, 90:100].all()
    assert not found[30, :70].any() and not found[30, 125:].any()


def test_orbit_offset_is_measured_across_the_line_of_sight():
    t = np.arange(-5, 6)[:, None]
    fly = np.array([0.0, 0.0, 7000.0])
    track = lambda shift: (np.array([600e3, -300e3, 0.0]) + shift + t * fly, np.repeat(fly[None], 11, 0))
    point = np.zeros(3)  # the satellite passes 600 km above (first axis) and 300 km to the side (second axis)
    angle = np.arctan2(300, 600)
    side = geometry.orbit_offset(point, track(np.zeros(3)), track(np.array([0.0, 100.0, 0.0])))
    assert abs(side) == pytest.approx(100 * np.cos(angle), abs=0.01)
    towards = -np.array([600.0, -300.0, 0.0]) / np.hypot(600, 300) * 100
    assert geometry.orbit_offset(point, track(np.zeros(3)), track(towards)) == pytest.approx(0, abs=0.01)


ORBIT = {"2026-02-11": 0.0, "2026-02-12": 300.0, "2026-02-13": 40.0, "2026-02-14": 80.0, "2026-02-15": -200.0}


def test_model_separates_orbit_distance_from_time():
    pairs = list(combinations(ORBIT, 2))
    lines = analyse.design(pairs, ORBIT)
    truth = 0.9 * 0.8 ** lines[:, 1] * 0.97 ** lines[:, 2]
    model = analyse.fit(np.repeat(truth[:, None], 3, 1), lines)
    assert np.exp(model[:, 0]) == pytest.approx([0.9, 0.8, 0.97], abs=1e-3)
    assert analyse.expect(model, lines[4]) == pytest.approx(np.full(3, truth[4]), abs=1e-3)
    assert analyse.explained(truth, lines, [1, 2]) == pytest.approx(1, abs=1e-6)
    assert analyse.explained(truth, lines, [1]) > analyse.explained(truth, lines, [2])


def test_partner_is_the_closest_orbit_of_the_last_days():
    assert analyse.best_partner("2026-02-14", list(ORBIT), ORBIT) == "2026-02-13"
    assert analyse.best_partner("2026-02-12", list(ORBIT), ORBIT) == "2026-02-11"


def test_changed_share_ignores_ground_where_nothing_could_be_seen():
    expected = np.full(1600, 0.8)
    expected[:400] = 0.2  # forest with a long orbit distance: low even without change
    seen = expected.copy()
    seen[:400] = 0.05
    seen[400:1000] = 0.2
    everywhere = np.ones(1600, bool)
    assert analyse.changed_share(seen, expected, everywhere) == pytest.approx(0.5)
    assert np.isnan(analyse.changed_share(seen, expected, expected < 0.3))


def test_run_finds_the_changed_part(tmp_path, monkeypatch):
    """Five days on a made-up flat island: on the last day the northern half changes."""
    shape, cells = (320, 320), 100
    xs, ys = np.meshgrid(np.arange(cells), np.arange(cells))
    rows, cols = (10 + 3.0 * xs).astype(np.float32), (10 + 3.0 * ys).astype(np.float32)
    height = np.full((cells, cells), 1100 + stack.GEOID, np.float32)
    height[cells // 2 :] += 1000
    ground = geometry.Ground(0, 0, 10, height, np.full((cells, cells), 60, np.uint8), xs, ys)
    base = echoes(shape)
    data = tmp_path / "data"
    data.mkdir()
    for day in ORBIT:
        image = mix(base, 0.95)
        if day == "2026-02-15":
            image[:, :160] = echoes((320, 160))
        stack.save(data / f"{day}.npy", image)
    (data / "shifts.json").write_text(json.dumps([dict(day=d, orbit=o) for d, o in ORBIT.items()]))
    monkeypatch.setattr(stack, "ground", lambda step=10.0: ground)
    monkeypatch.setattr(analyse, "CALM_UNTIL", "2026-02-14")
    pairs = list(combinations(ORBIT, 2))
    store = np.stack([np.nan_to_num(analyse.place(coherence(stack.load(data / f"{a}.npy"), stack.load(data / f"{b}.npy")),
                                                  (rows, cols)) * 250, nan=255).round() for a, b in pairs]).astype(np.uint8)
    outputs, results = tmp_path / "outputs", tmp_path / "results"
    outputs.mkdir(), results.mkdir()
    np.save(outputs / "pairs.npy", store)
    s = analyse.summarise(data, outputs, results, list(ORBIT), ORBIT, ground, (rows, cols), pairs)
    assert s["changed_last_day"] == pytest.approx(0.5, abs=0.05)
    assert s["changed_on_calm_days"]["highest"] < 0.05
    last = list(csv.DictReader(open(results / "days.csv")))[-1]
    assert float(last["1000-1200 m"]) > 0.95 and float(last["2000-2200 m"]) < 0.05
    with rasterio.open(outputs / "against_expected_2026-02-15.tif") as src:
        assert src.crs.to_epsg() == 32628 and src.read(1)[20, 50] < 60 < src.read(1)[80, 50]


def test_dates():
    assert analyse.days_apart("2026-02-11", "2026-02-26") == 15
    assert slc.day(slc.STACK[0]) == "2026-02-11"
    assert [analyse.days_apart(slc.day(a), slc.day(b)) for a, b in zip(slc.STACK, slc.STACK[1:])] == [1] * 15


def test_read_scales_amplitude_and_phase(tmp_path):
    coeff = lambda **k: [k.get(f"c{i}", 0.0) for i in range(20)]
    rpc = RPC(height_off=0, height_scale=1000, lat_off=28, lat_scale=0.1, long_off=-16, long_scale=0.1, line_off=200,
              line_scale=200, samp_off=200, samp_scale=200, line_num_coeff=coeff(c2=-1.0), line_den_coeff=coeff(c0=1.0),
              samp_num_coeff=coeff(c1=1.0), samp_den_coeff=coeff(c0=1.0))
    name = "scene"
    (tmp_path / name).mkdir()
    phase_scale = 2 * np.pi / 65535
    with rasterio.open(tmp_path / name / f"{name}_SLC.tif", "w", driver="GTiff", width=400, height=400, count=2,
                       dtype="uint16", rpcs=rpc) as dst:
        dst.write(np.full((400, 400), 1000, np.uint16), 1)
        dst.write(np.full((400, 400), round((np.pi / 2 + np.pi) / phase_scale), np.uint16), 2)
        dst.scales, dst.offsets = (0.5, phase_scale), (0.0, -np.pi)
        dst.update_tags(ICEYE_PROPERTIES=json.dumps({"iceye:calibration_factor": 0.04, "sar:pixel_spacing_range": 1.0,
                                                    "sar:pixel_spacing_azimuth": 2.0, "iceye:orbit_states": [
                                                        {"position": [7e6, 0, 0], "velocity": [0, 0, 7e3]}]}))
    patch = slc.read(name, -16.0, 28.0, 0.0, (64, 96), str(tmp_path))
    assert patch.data.shape == (64, 96)
    assert abs(patch.row0 + 32 - 200) <= 1 and abs(patch.col0 + 48 - 200) <= 1
    assert patch.data[5, 5] == pytest.approx(100j, abs=0.05)  # 1000 * 0.5 * sqrt(0.04), a quarter turn
    assert patch.azimuth_spacing == 2.0


def test_half_precision_file_keeps_the_image(tmp_path):
    a = echoes((64, 64))
    stack.save(tmp_path / "a.npy", a)
    assert np.allclose(stack.load(tmp_path / "a.npy"), a, rtol=2e-3, atol=1e-4)
