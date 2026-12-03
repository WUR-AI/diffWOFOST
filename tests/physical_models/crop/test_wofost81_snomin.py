"""WOFOST 8.1 + SNOMIN matches PCSE daily, is differentiable, and batches.

Crop parameters come from the WOFOST 8.1 repository that PCSE selects for this
model. The soil profile is the example in ``pcse.soil.soil_profile.SoilProfile``.
Site values are the defaults of ``WOFOST81SiteDataProvider_SNOMIN``, plus the
four quantities that provider requires. The daily comparison uses the full
2010-03-25 to 2010-12-31 series from a PCSE 7.2 test file.
"""

import datetime as dt
import inspect
import tempfile
import textwrap
from functools import lru_cache
from pathlib import Path
import pytest
import torch
import yaml
from pcse.base import ParameterProvider as PcseParameterProvider
from pcse.base import WeatherDataContainer
from pcse.base import WeatherDataProvider
from pcse.input import WOFOST81SiteDataProvider_SNOMIN
from pcse.input import YAMLAgroManagementReader
from pcse.input import YAMLCropDataProvider
from pcse.models import Wofost81_NWLP_MLWB_SNOMIN
from pcse.soil.soil_profile import SoilProfile
from diffwofost.physical_models.config import ComputeConfig
from diffwofost.physical_models.config import Configuration
from diffwofost.physical_models.crop.wofost81 import Wofost81
from diffwofost.physical_models.engine import Engine
from diffwofost.physical_models.parameter_providers import ParameterProvider
from diffwofost.physical_models.soil.snomin import _sum_soil
from diffwofost.physical_models.soil.soil_wrappers import SoilModuleWrapper_NWLP_MLWB_SNOMIN
from diffwofost.physical_models.test import calculate_numerical_grad
from diffwofost.physical_models.test import get_test_data

_WEATHER = (
    Path(__file__).resolve().parents[1] / "test_data" / "test_potentialproduction_wofost72_05.yaml"
)
# Gradient and batch checks repeat the run. The daily comparison uses every day.
_SHORT_RUN = 31
_CROP_NAME = "wheat"
_VARIETY_NAME = "Winter_wheat_101"

# Daily crop, water and nitrogen outputs. Layered variables are compared per layer.
_DAILY = (
    "DVS",
    "LAI",
    "TAGP",
    "TWLV",
    "TWST",
    "TWSO",
    "TRA",
    "TRAMX",
    "NAVAIL",
    "NuptakeTotal",
    "NamountLV",
    "NamountST",
    "NamountRT",
    "NamountSO",
)
_LAYERED = ("SM", "NH4", "NO3")
_PROFILE = ("ORGMATT", "CORGT", "NORGT")


@lru_cache(maxsize=2)
def _weather_rows(n_days=None):
    """Weather from a PCSE potential-production test file, optionally truncated."""
    series = get_test_data(_WEATHER)["WeatherVariables"]
    if n_days is not None:
        series = series[:n_days]
    rows = []
    for row in series:
        item = {key: value for key, value in row.items() if key != "SNOWDEPTH"}
        item["DTEMP"] = 0.5 * (item["TEMP"] + item["TMAX"])
        rows.append(item)
    return rows


def _period(n_days=None):
    rows = _weather_rows(n_days)
    return rows[0]["DAY"], rows[-1]["DAY"]


class _CallableWeather(WeatherDataProvider):
    def __init__(self, rows):
        super().__init__()
        for row in rows:
            container = WeatherDataContainer(**row)
            self._store_WeatherDataContainer(container, container.DAY)


def _example_soil():
    """Load the soil-profile example published in the PCSE SoilProfile docstring."""
    lines = inspect.getdoc(SoilProfile).splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == "SoilLayerTypes:")
    end = next(i for i, line in enumerate(lines) if line.strip().startswith("GroundWater:"))
    parsed = yaml.safe_load(textwrap.dedent("\n".join(lines[start : end + 1])))
    profile = parsed["SoilProfileDescription"]
    # The example's SubSoilType merge omits FSOMI. SoilLayer always reads it,
    # and the same example sets FSOMI to 0 on the deeper layers.
    if "FSOMI" not in profile["SubSoilType"]:
        profile["SubSoilType"]["FSOMI"] = 0.0
    rootable = sum(layer["Thickness"] for layer in profile["SoilLayers"])
    return {"RDMSOL": float(rootable), "SoilProfileDescription": profile}


def _agro(
    timed_events="null",
    calendar="CropCalendar",
    end_days=300,
    extra="",
    fallow_after=False,
):
    """Campaign covering the weather series. ``timed_events`` is a YAML fragment.

    ``fallow_after`` keeps the run going after harvest. A fallow campaign on
    the next day stops the agromanager from terminating when the crop
    finishes, and a trailing empty campaign after the weather series sets the
    timer end. Residue rates are integrated on the day after harvest, so the
    run has to reach that day.
    """
    start, weather_end = _period()
    harvest = start + dt.timedelta(days=end_days)
    fallow = ""
    if fallow_after:
        fallow_day = harvest + dt.timedelta(days=1)
        trailer = weather_end + dt.timedelta(days=1)
        fallow = f"""
- {fallow_day.isoformat()}:
    CropCalendar: null
    TimedEvents: null
    StateEvents: null
- {trailer.isoformat()}:
    CropCalendar: null
    TimedEvents: null
    StateEvents: null
"""
    # The reader opens the path itself. A fixed /tmp path does not exist on Windows.
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
        agro_path = Path(handle.name)
        handle.write(
            f"""
AgroManagement:
- {start.isoformat()}:
    {calendar}:
        crop_name: {_CROP_NAME}
        variety_name: {_VARIETY_NAME}
        crop_start_date: {start.isoformat()}
        crop_start_type: sowing
        crop_end_date: {harvest.isoformat()}
        crop_end_type: harvest
        max_duration: {end_days}
{extra}
    TimedEvents: {timed_events}
    StateEvents: null
{fallow}"""
        )
    try:
        return YAMLAgroManagementReader(str(agro_path))
    finally:
        agro_path.unlink(missing_ok=True)


def _providers(timed_events="null", **agro):
    crop = YAMLCropDataProvider(Wofost81_NWLP_MLWB_SNOMIN)
    crop.set_active_crop(_CROP_NAME, _VARIETY_NAME)
    soil = _example_soil()
    n_layers = len(soil["SoilProfileDescription"]["SoilLayers"])
    # WAV, CO2, NH4I and NO3I have no default. The amounts sit inside the
    # ranges checked by WOFOST81SiteDataProvider_SNOMIN.
    site = WOFOST81SiteDataProvider_SNOMIN(
        WAV=20.0,
        CO2=360.0,
        NH4I=[10.0] * n_layers,
        NO3I=[1.0] * n_layers,
    )
    # PCSE 6.1 layered evapotranspiration requires OMEGAC. The published wheat
    # file does not define it. 1.0 leaves the compensation multiplier at 1.
    if "OMEGAC" not in crop:
        site["OMEGAC"] = 1.0
    return crop, soil, site, _agro(timed_events, **agro)


def _config(output_vars=None):
    return Configuration(
        CROP=Wofost81,
        SOIL=SoilModuleWrapper_NWLP_MLWB_SNOMIN,
        OUTPUT_VARS=output_vars or [*_DAILY, *_LAYERED, *_PROFILE],
    )


def _numbers(value):
    """Flatten a scalar, array or tensor to a list of Python floats."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return [float(item) for item in value.detach().reshape(-1)]
    if hasattr(value, "tolist"):
        raw = value.tolist()
        if isinstance(raw, list):
            flat = []
            for item in raw:
                if isinstance(item, list):
                    flat.extend(item)
                else:
                    flat.append(item)
            return [float(item) for item in flat]
        return [float(raw)]
    return [float(value)]


def _close(actual, expected, tol=1e-4):
    return abs(actual - expected) <= tol + tol * abs(expected)


# One float step around field capacity opens drainage on one side and holds
# the water on the other. That shifts SM by about 0.004 and NAVAIL by about 0.002.
_FC_TOLERANCE = {"SM": 5e-3, "NAVAIL": 2e-3}


def _assert_series(reference, model, tol=1e-4, names=None, tolerances=None):
    assert len(reference) == len(model)
    if names is None:
        names = (*_DAILY, *_LAYERED)
    if tolerances is None:
        tolerances = {}
    for day_index, (ref_day, diff_day) in enumerate(zip(reference, model, strict=True)):
        assert ref_day["day"] == diff_day["day"]
        for name in names:
            ref_values = _numbers(ref_day.get(name))
            diff_values = _numbers(diff_day.get(name))
            if ref_values is None and diff_values is None:
                continue
            assert ref_values is not None and diff_values is not None, (day_index, name)
            assert len(ref_values) == len(diff_values), (day_index, name, ref_values, diff_values)
            for layer, (actual, expected) in enumerate(zip(diff_values, ref_values, strict=True)):
                assert _close(actual, expected, tolerances.get(name, tol)), (
                    name,
                    ref_day["day"],
                    layer,
                    actual,
                    expected,
                )


def _run_pcse(output_vars, site_overrides=None, timed_events="null", n_days=None, **agro):
    crop, soil, site, agro = _providers(timed_events, **agro)
    if site_overrides:
        site = {**site, **site_overrides}
    rows = _weather_rows(n_days)
    reference = Wofost81_NWLP_MLWB_SNOMIN(
        PcseParameterProvider(cropdata=crop, soildata=soil, sitedata=site),
        _CallableWeather(rows),
        agro,
        output_vars=output_vars,
    )
    reference.run_till(rows[-1]["DAY"])
    return reference.get_output()


def _run_diff(overrides=None, timed_events="null", n_days=None, output_vars=None, **agro):
    crop, soil, site, agro = _providers(timed_events, **agro)
    params = ParameterProvider(cropdata=crop, soildata=soil, sitedata=site)
    params.set_active_crop(_CROP_NAME, _VARIETY_NAME, "sowing", "harvest")
    for name, value in (overrides or {}).items():
        params[name] = value
    rows = _weather_rows(n_days)
    model = Engine(_config(output_vars))
    model.setup(params, iter(rows), agro)
    model.run_till(rows[-1]["DAY"])
    return model.get_output()


def _member(value, index):
    """Take one batch member from a stored output value."""
    if isinstance(value, torch.Tensor):
        if value.dim() == 0:
            return value
        return value.select(-1, index)
    return value


def _application_events():
    """Two amendments during the season.

    The first is deeper than the top layer, so it is split across layers.
    The second sits on the top-layer boundary. Both carry mineral nitrogen
    and organic matter, which is what ``apply_n_snomin`` expects.
    """
    start, _end = _period()
    first = start + dt.timedelta(days=8)
    second = start + dt.timedelta(days=21)
    return f"""
      - event_signal: apply_n_snomin
        name: Test nitrogen amendments
        comment: amount in kg material/ha, depth in cm, age in years
        events_table:
        - {first.isoformat()}:
            amount: 100
            application_depth: 25
            cnratio: 10
            initial_age: 1
            f_NH4N: 0.15
            f_NO3N: 0.05
            f_orgmat: 0.4
        - {second.isoformat()}:
            amount: 80
            application_depth: 10
            cnratio: 20
            initial_age: 0.5
            f_NH4N: 0.05
            f_NO3N: 0.2
            f_orgmat: 0.6
"""


def _series_diverges(left, right, name):
    """First day on which one output series leaves the other."""
    for left_day, right_day in zip(left, right, strict=True):
        left_values = _numbers(left_day[name])
        right_values = _numbers(right_day[name])
        if any(not _close(got, want) for got, want in zip(left_values, right_values, strict=True)):
            return left_day["day"]
    return None


def test_nitrogen_application_matches_pcse():
    """Timed apply_n_snomin events match PCSE on every following day.

    The signal queues the amendment during that day's rate calculation. The
    layer pools change when those rates are integrated, which is the next day.
    """
    ComputeConfig.set_dtype(torch.float64)
    ComputeConfig.set_device("cpu")
    events = _application_events()
    names = (*_DAILY, *_LAYERED, *_PROFILE)
    reference = _run_pcse(list(names), timed_events=events)
    model = _run_diff(timed_events=events)
    _assert_series(reference, model, names=names, tolerances=_FC_TOLERANCE)

    untouched = _run_pcse(["NH4", "NO3", "NAVAIL", *_PROFILE])
    start, _end = _period()
    integrated = start + dt.timedelta(days=9)
    assert _series_diverges(reference, untouched, "NH4") == integrated
    assert _series_diverges(reference, untouched, "ORGMATT") == integrated


def test_daily_outputs_match_pcse():
    """Every simulated day matches PCSE, not only the final day."""
    ComputeConfig.set_dtype(torch.float64)
    ComputeConfig.set_device("cpu")
    reference = _run_pcse([*_DAILY, *_LAYERED])
    model = _run_diff()
    _assert_series(reference, model, tolerances=_FC_TOLERANCE)


class _LastDay:
    """Run the short window and return the final-day outputs."""

    def __call__(self, overrides):
        last = _run_diff(overrides, n_days=_SHORT_RUN)[-1]
        result = {}
        for name, value in last.items():
            if isinstance(value, torch.Tensor):
                result[name] = value
            elif value is not None and name in {"TAGP", "SM", "NO3"}:
                result[name] = torch.tensor(value, dtype=torch.float64)
        return result


@pytest.mark.parametrize(
    ("parameter", "output_name"),
    [
        ("CVL", "TAGP"),
        ("WAV", "SM"),
        # Early-season uptake is demand-limited, so NuptakeTotal does not depend
        # on the nitrification rate. Nitrate does: KNIT_REF converts NH4 to NO3.
        ("KNIT_REF", "NO3"),
    ],
)
def test_autograd_matches_numerical_gradient(parameter, output_name):
    """Central differences agree with autograd for crop, water and SNOMIN parameters."""
    ComputeConfig.set_dtype(torch.float64)
    ComputeConfig.set_device("cpu")
    crop, soil, site, _agro = _providers()
    baseline = ParameterProvider(cropdata=crop, soildata=soil, sitedata=site)
    baseline.set_active_crop(_CROP_NAME, _VARIETY_NAME, "sowing", "harvest")
    param = torch.nn.Parameter(torch.tensor(float(baseline[parameter]), dtype=torch.float64))

    numerical_grad = calculate_numerical_grad(lambda: _LastDay(), parameter, param, output_name)
    loss = _LastDay()({parameter: param})[output_name].sum()
    autograd = torch.autograd.grad(loss, param)[0]

    assert torch.isfinite(autograd).all()
    assert torch.any(autograd != 0), (parameter, output_name, autograd)
    torch.testing.assert_close(numerical_grad, autograd, rtol=1e-3, atol=1e-3)


def test_soil_sums_keep_the_batch_axis():
    """Profile totals sum amendments and layers, and leave each batch member."""
    organic = torch.tensor(
        [
            [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]],
            [[4.0, 40.0], [5.0, 50.0], [6.0, 60.0]],
        ]
    )
    mineral = torch.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    torch.testing.assert_close(_sum_soil(organic, batch_ndim=1), torch.tensor([21.0, 210.0]))
    torch.testing.assert_close(_sum_soil(mineral, batch_ndim=1), torch.tensor([6.0, 60.0]))
    torch.testing.assert_close(_sum_soil(mineral[:, 0], batch_ndim=0), torch.tensor(6.0))


def test_batched_trajectories_match_independent_runs():
    """Batch members keep separate emergence, water and nitrogen histories.

    TSUMEM changes the emergence day (minimum-temperature window and crop N).
    WAV changes the layered water balance. KNIT_REF changes SNOMIN nitrification.
    """
    ComputeConfig.set_dtype(torch.float64)
    ComputeConfig.set_device("cpu")
    crop, soil, site, _agro = _providers()
    baseline = ParameterProvider(cropdata=crop, soildata=soil, sitedata=site)
    baseline.set_active_crop(_CROP_NAME, _VARIETY_NAME, "sowing", "harvest")
    tsumem = float(baseline["TSUMEM"])
    wav = float(baseline["WAV"])
    knit = float(baseline["KNIT_REF"])
    member_values = {
        "TSUMEM": (tsumem, tsumem * 1.8),
        "WAV": (wav, wav * 0.25),
        "KNIT_REF": (knit, knit * 4.0),
    }
    batched = {
        name: torch.tensor(pair, dtype=torch.float64) for name, pair in member_values.items()
    }
    batch_output = _run_diff(batched, n_days=_SHORT_RUN)
    scalar_outputs = []
    for index in range(2):
        overrides = {
            name: torch.tensor(pair[index], dtype=torch.float64)
            for name, pair in member_values.items()
        }
        scalar_outputs.append(_run_diff(overrides, n_days=_SHORT_RUN))

    names = (
        "DVS",
        "LAI",
        "TAGP",
        "TRA",
        "NAVAIL",
        "NuptakeTotal",
        "SM",
        "NH4",
        "NO3",
        *_PROFILE,
    )
    for index, scalar in enumerate(scalar_outputs):
        assert len(scalar) == len(batch_output)
        for ref_day, batch_day in zip(scalar, batch_output, strict=True):
            assert ref_day["day"] == batch_day["day"]
            for name in names:
                expected = _numbers(ref_day[name])
                actual = _numbers(_member(batch_day[name], index))
                assert expected is not None and actual is not None
                for layer, (got, want) in enumerate(zip(actual, expected, strict=True)):
                    assert _close(got, want, tol=1e-5), (
                        index,
                        name,
                        ref_day["day"],
                        layer,
                        got,
                        want,
                    )

    last = batch_output[-1]
    dvs = [_numbers(_member(last["DVS"], index))[0] for index in range(2)]
    sm = [_numbers(_member(last["SM"], index))[0] for index in range(2)]
    navail = [_numbers(_member(last["NAVAIL"], index))[0] for index in range(2)]
    assert not _close(dvs[0], dvs[1], tol=1e-6)
    assert not _close(sm[0], sm[1], tol=1e-6)
    assert not _close(navail[0], navail[1], tol=1e-6)


def _batch_member(output, index):
    """Slice one member out of a batched engine output series."""
    member = []
    for day in output:
        sliced = dict(day)
        for name in (*_DAILY, *_LAYERED, *_PROFILE, "WLV", "WST", "WSO", "WRT"):
            if name in sliced and sliced[name] is not None:
                sliced[name] = _member(sliced[name], index)
        member.append(sliced)
    return member


# Crop pools and rates that must not move while a member is still emerging.
# DVS itself advances towards emergence, and the soil keeps its own water balance.
_CROP_HELD = (
    "LAI",
    "TAGP",
    "TWLV",
    "TWST",
    "TWSO",
    "TRA",
    "TRAMX",
    "NuptakeTotal",
    "NamountLV",
    "NamountST",
    "NamountRT",
    "NamountSO",
)


def test_pre_emergence_member_keeps_crop_states():
    """One emerged member does not move the crop states of a member still at DVS < 0.

    The batch continues once any member has emerged. This checks that the
    still-emerging member keeps the crop pools from the sowing day, and that
    the emerged member matches its own single-crop run.
    """
    ComputeConfig.set_dtype(torch.float64)
    ComputeConfig.set_device("cpu")
    crop, soil, site, _agro = _providers()
    baseline = ParameterProvider(cropdata=crop, soildata=soil, sitedata=site)
    baseline.set_active_crop(_CROP_NAME, _VARIETY_NAME, "sowing", "harvest")
    tsumem = float(baseline["TSUMEM"])
    pair = (tsumem, tsumem * 1.8)
    batched = {"TSUMEM": torch.tensor(pair, dtype=torch.float64)}
    batch_output = _run_diff(batched, n_days=_SHORT_RUN)
    emerged = _run_diff({"TSUMEM": torch.tensor(pair[0], dtype=torch.float64)}, n_days=_SHORT_RUN)

    held = {name: _numbers(_member(batch_output[0][name], 1)) for name in _CROP_HELD}
    mixed_days = 0
    for day in batch_output:
        late_dvs = _numbers(_member(day["DVS"], 1))[0]
        early_dvs = _numbers(_member(day["DVS"], 0))[0]
        if late_dvs < 0.0:
            for name, initial in held.items():
                actual = _numbers(_member(day[name], 1))
                for got, want in zip(actual, initial, strict=True):
                    assert _close(got, want, tol=1e-8), (name, day["day"], got, want)
        if late_dvs < 0.0 and early_dvs >= 0.0:
            mixed_days += 1
    assert mixed_days > 0

    for ref_day, batch_day in zip(emerged, batch_output, strict=True):
        for name in ("DVS", *_CROP_HELD):
            expected = _numbers(ref_day[name])
            actual = _numbers(_member(batch_day[name], 0))
            for got, want in zip(actual, expected, strict=True):
                assert _close(got, want, tol=1e-5), (name, ref_day["day"], got, want)


def test_mixed_ifunrn_matches_independent_runs():
    """IFUNRN 0 and 1 in one batch match separate scalar runs.

    The SNOMIN site provider defaults NOTINF to 0, which makes the fixed and
    storm-size formulas identical. A nonzero NOTINF makes IFUNRN select
    different infiltration rates on days when the PCSE rainfall is not zero.

    PCSE's layered water balance reads NINFTB when IFUNRN is 1, but never
    builds that curve. Only the IFUNRN = 0 member is compared with PCSE. The
    port uses the infiltration table from PCSE's classic water balance.
    """
    ComputeConfig.set_dtype(torch.float64)
    ComputeConfig.set_device("cpu")
    notinf = 0.25
    output_vars = [*_DAILY, *_LAYERED]
    pcse_fixed = _run_pcse(
        output_vars, site_overrides={"IFUNRN": 0, "NOTINF": notinf}, n_days=_SHORT_RUN
    )
    scalar_runs = [
        _run_diff(
            {
                "IFUNRN": torch.tensor(ifunrn, dtype=torch.float64),
                "NOTINF": torch.tensor(notinf, dtype=torch.float64),
            },
            n_days=_SHORT_RUN,
        )
        for ifunrn in (0.0, 1.0)
    ]
    batch = _run_diff(
        {
            "IFUNRN": torch.tensor([0.0, 1.0], dtype=torch.float64),
            "NOTINF": torch.tensor([notinf, notinf], dtype=torch.float64),
        },
        n_days=_SHORT_RUN,
    )

    _assert_series(pcse_fixed, scalar_runs[0])
    for index, scalar in enumerate(scalar_runs):
        _assert_series(scalar, _batch_member(batch, index))

    diverged = False
    for day in batch:
        first = _numbers(_member(day["SM"], 0))
        second = _numbers(_member(day["SM"], 1))
        pairs = zip(first, second, strict=True)
        if any(not _close(left, right, tol=1e-6) for left, right in pairs):
            diverged = True
            break
    assert diverged


_RESIDUE_EXTRA = """
        frac_LV_harvested: 0.5
        frac_ST_harvested: 0.8
        frac_SO_harvested: 1.0
        ploughing_depth: 25"""
_RESIDUE_FRACTIONS = {"LV": 0.5, "ST": 0.8, "SO": 1.0}
_RESIDUE_ORGANS = ("WLV", "WST", "WSO", "WRT", "NamountLV", "NamountST", "NamountSO", "NamountRT")


def _day(series, day):
    return next(row for row in series if row["day"] == day)


def _scalar(row, name):
    return _numbers(row[name])[0]


def test_crop_residues_conserve_nitrogen_and_match_pcse_biomass():
    """Residues show up after harvest and move the crop's own nitrogen into the soil.

    The campaign continues for a fallow day so the incorporation, which is
    integrated on the day after harvest, is in the output. PCSE 6.1 multiplies
    residue biomass by the organ nitrogen totals and therefore creates
    nitrogen; organic matter and carbon still follow PCSE.
    """
    ComputeConfig.set_dtype(torch.float64)
    ComputeConfig.set_device("cpu")
    start, _end = _period(_SHORT_RUN)
    harvest = start + dt.timedelta(days=20)
    incorporated = harvest + dt.timedelta(days=1)
    campaign = dict(
        n_days=_SHORT_RUN,
        end_days=20,
        extra=_RESIDUE_EXTRA,
        fallow_after=True,
    )
    organ_names = [*_DAILY, *_PROFILE, *_RESIDUE_ORGANS]
    reference = _run_pcse(
        ["ORGMATT", "CORGT", "NORGT"],
        calendar="CropCalendarWithCropResidues",
        **campaign,
    )
    residue = _run_diff(
        output_vars=organ_names, calendar="CropCalendarWithCropResidues", **campaign
    )
    plain = _run_diff(calendar="CropCalendar", n_days=_SHORT_RUN, end_days=20, fallow_after=True)

    assert len(residue) == _SHORT_RUN
    assert residue[-1]["day"] > harvest
    residue_pools = _day(residue, incorporated)
    plain_pools = _day(plain, incorporated)
    # Profile totals are tens of thousands of kg/ha, so a relative tolerance
    # would hide the few kilograms that harvest residues add.
    assert abs(_scalar(residue_pools, "ORGMATT") - _scalar(plain_pools, "ORGMATT")) > 1.0
    assert abs(_scalar(residue_pools, "NORGT") - _scalar(plain_pools, "NORGT")) > 0.01
    _assert_series(reference, residue, names=["ORGMATT", "CORGT"])

    harvest_row = _day(residue, harvest)
    conserved = sum(
        (1.0 - _RESIDUE_FRACTIONS[organ]) * _scalar(harvest_row, f"Namount{organ}")
        for organ in ("LV", "ST", "SO")
    )
    conserved += _scalar(harvest_row, "NamountRT")
    # PCSE multiplies the leftover biomass by the nitrogen total. That product
    # is not a nitrogen amount; the soil input above is the leftover total.
    pcse_shoot_nitrogen = sum(
        (1.0 - _RESIDUE_FRACTIONS[organ])
        * _scalar(harvest_row, f"W{organ}")
        * _scalar(harvest_row, f"Namount{organ}")
        for organ in ("LV", "ST", "SO")
    )
    added = _scalar(residue_pools, "NORGT") - _scalar(plain_pools, "NORGT")
    assert _close(added, conserved, tol=1e-3)
    pcse_total = pcse_shoot_nitrogen + _scalar(harvest_row, "NamountRT")
    assert not _close(added, pcse_total, tol=1e-2)
    pcse_norg = _scalar(_day(reference, incorporated), "NORGT")
    assert not _close(_scalar(residue_pools, "NORGT"), pcse_norg)


def test_full_shoot_harvest_keeps_finite_nitrogen_gradients():
    """Harvesting every shoot leaves a finite gradient on the soil nitrogen.

    The leftover shoot nitrogen is zero, so the C:N ratio must not divide by
    that zero. The forward value was already finite; the backward pass is not.
    """
    ComputeConfig.set_dtype(torch.float64)
    ComputeConfig.set_device("cpu")
    extra = """
        frac_LV_harvested: 1.0
        frac_ST_harvested: 1.0
        frac_SO_harvested: 1.0
        ploughing_depth: 25"""
    campaign = dict(
        n_days=_SHORT_RUN,
        calendar="CropCalendarWithCropResidues",
        end_days=20,
        extra=extra,
        fallow_after=True,
    )
    crop, soil, site, _ignored = _providers()
    baseline = ParameterProvider(cropdata=crop, soildata=soil, sitedata=site)
    baseline.set_active_crop(_CROP_NAME, _VARIETY_NAME, "sowing", "harvest")
    learned = {
        name: torch.nn.Parameter(torch.tensor(float(baseline[name]), dtype=torch.float64))
        for name in ("CVL", "SPAN")
    }
    start, _end = _period(_SHORT_RUN)
    incorporated = start + dt.timedelta(days=21)
    output = _run_diff(learned, output_vars=["NORGT"], **campaign)
    loss = _day(output, incorporated)["NORGT"].sum()
    gradients = torch.autograd.grad(loss, list(learned.values()))
    assert torch.isfinite(loss)
    for name, gradient in zip(("CVL", "SPAN"), gradients, strict=True):
        assert torch.isfinite(gradient).all(), name


def test_batch_as_wide_as_the_profile_matches_scalar_runs():
    """Six runs on the six-layer profile keep a batch axis through deposition and harvest.

    Deposition uses the mineral pools built at initialisation. Residues append
    a row at harvest. Both used to treat a layer axis of that same length as
    the batch.
    """
    ComputeConfig.set_dtype(torch.float64)
    ComputeConfig.set_device("cpu")
    n_layers = len(_example_soil()["SoilProfileDescription"]["SoilLayers"])
    crop, soil, site, _ignored = _providers()
    baseline = ParameterProvider(cropdata=crop, soildata=soil, sitedata=site)
    baseline.set_active_crop(_CROP_NAME, _VARIETY_NAME, "sowing", "harvest")
    knit = float(baseline["KNIT_REF"])
    factors = torch.linspace(0.5, 1.5, n_layers, dtype=torch.float64)
    campaign = dict(
        n_days=8,
        calendar="CropCalendarWithCropResidues",
        end_days=5,
        extra=_RESIDUE_EXTRA,
        fallow_after=True,
    )
    scalars = [
        _run_diff(
            {"KNIT_REF": torch.tensor(knit * float(factor), dtype=torch.float64)},
            output_vars=["NH4", "NORGT"],
            **campaign,
        )
        for factor in factors
    ]
    batch = _run_diff(
        {"KNIT_REF": knit * factors},
        output_vars=["NH4", "NORGT"],
        **campaign,
    )
    for index, scalar in enumerate(scalars):
        _assert_series(_batch_member(batch, index), scalar, names=["NH4", "NORGT"])


def test_batched_residues_match_scalar_runs():
    """Each member of a harvest batch matches its own scalar run."""
    ComputeConfig.set_dtype(torch.float64)
    ComputeConfig.set_device("cpu")
    campaign = dict(
        n_days=_SHORT_RUN,
        calendar="CropCalendarWithCropResidues",
        end_days=20,
        extra=_RESIDUE_EXTRA,
        fallow_after=True,
    )
    scalars = [
        _run_diff(
            {"IFUNRN": torch.tensor(value, dtype=torch.float64)},
            output_vars=[*_PROFILE],
            **campaign,
        )
        for value in (0.0, 1.0)
    ]
    batch = _run_diff(
        {
            "IFUNRN": torch.tensor([0.0, 1.0], dtype=torch.float64),
        },
        output_vars=[*_PROFILE],
        **campaign,
    )
    for index, scalar in enumerate(scalars):
        _assert_series(_batch_member(batch, index), scalar, names=_PROFILE)


def test_harvest_residues_keep_same_day_fertilizer():
    """A mineral amendment on the harvest day is not replaced by the residue event."""
    ComputeConfig.set_dtype(torch.float64)
    ComputeConfig.set_device("cpu")
    start, _end = _period(_SHORT_RUN)
    harvest = start + dt.timedelta(days=20)
    incorporated = harvest + dt.timedelta(days=1)
    fertilizer = f"""
      - event_signal: apply_n_snomin
        name: Harvest day fertilizer
        comment: amount in kg material/ha
        events_table:
        - {harvest.isoformat()}:
            amount: 100
            application_depth: 10
            cnratio: 10
            initial_age: 1
            f_NH4N: 0.15
            f_NO3N: 0.05
            f_orgmat: 0.4
"""
    campaign = dict(n_days=_SHORT_RUN, end_days=20, extra=_RESIDUE_EXTRA, fallow_after=True)
    with_fertilizer = _run_diff(
        timed_events=fertilizer,
        calendar="CropCalendarWithCropResidues",
        output_vars=["NH4"],
        **campaign,
    )
    residues_only = _run_diff(
        calendar="CropCalendarWithCropResidues",
        output_vars=["NH4"],
        **campaign,
    )
    # Internal NH4 is kg/m2. One kilogram per hectare is 1e-4 kg/m2.
    added = sum(_numbers(_day(with_fertilizer, incorporated)["NH4"])) - sum(
        _numbers(_day(residues_only, incorporated)["NH4"])
    )
    assert added > 1e-4
