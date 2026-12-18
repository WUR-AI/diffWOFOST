"""WOFOST 8.1 potential production matches PCSE each day.

The crop is the 8.1 wheat from PCSE's parameter repository. Soil moisture
comes from PCSE's ``DummySoilDataProvider``, which is the soil used when
production does not depend on a real profile. Site CO2 is the documented
default of the WOFOST 8.1 classic site provider. Weather is the full
2010-03-25 to 2010-12-31 series from a PCSE 7.2 potential-production file.
"""

import datetime as dt
import tempfile
from pathlib import Path
import pandas as pd
import torch
from pcse.base import ParameterProvider as PcseParameterProvider
from pcse.base import WeatherDataContainer
from pcse.base import WeatherDataProvider
from pcse.input import DummySoilDataProvider
from pcse.input import YAMLAgroManagementReader
from pcse.input import YAMLCropDataProvider
from pcse.models import Wofost81_PP
from diffwofost.physical_models.config import ComputeConfig
from diffwofost.physical_models.config import Configuration
from diffwofost.physical_models.crop.wofost81 import Wofost81
from diffwofost.physical_models.engine import Engine
from diffwofost.physical_models.parameter_providers import ParameterProvider
from diffwofost.physical_models.soil.n_soil_dynamics import N_PotentialProduction
from diffwofost.physical_models.soil.soil_wrappers import SoilModuleWrapper_PP
from diffwofost.physical_models.test import calculate_numerical_grad
from diffwofost.physical_models.test import get_test_data
from diffwofost.physical_models.variablekiosk import VariableKiosk
from diffwofost.physical_models.weather import to_weather_data_iterator

_WEATHER = (
    Path(__file__).resolve().parents[1] / "test_data" / "test_potentialproduction_wofost72_05.yaml"
)
# Gradient checks repeat the run. The daily comparison uses the whole series.
_SHORT_RUN = 31
_CROP_NAME = "wheat"
_VARIETY_NAME = "Winter_wheat_101"
# Documented default of WOFOST81SiteDataProvider_Classic.
_CO2 = 360.0
_DAILY = (
    "DVS",
    "LAI",
    "TAGP",
    "TWLV",
    "TWST",
    "TWSO",
    "TRA",
    "SM",
    "NAVAIL",
    "NuptakeTotal",
    "NamountLV",
    "NamountST",
    "NamountRT",
    "NamountSO",
)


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


class _CallableWeather(WeatherDataProvider):
    def __init__(self, rows):
        super().__init__()
        for row in rows:
            container = WeatherDataContainer(**row)
            self._store_WeatherDataContainer(container, container.DAY)


def _agro():
    start = _weather_rows()[0]["DAY"]
    harvest = start + dt.timedelta(days=300)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
        agro_path = Path(handle.name)
        handle.write(
            f"""
AgroManagement:
- {start.isoformat()}:
    CropCalendar:
        crop_name: {_CROP_NAME}
        variety_name: {_VARIETY_NAME}
        crop_start_date: {start.isoformat()}
        crop_start_type: sowing
        crop_end_date: {harvest.isoformat()}
        crop_end_type: harvest
        max_duration: 300
    TimedEvents: null
    StateEvents: null
"""
        )
    try:
        return YAMLAgroManagementReader(str(agro_path))
    finally:
        agro_path.unlink(missing_ok=True)


def _inputs():
    crop = YAMLCropDataProvider(Wofost81_PP)
    return crop, DummySoilDataProvider(), {"CO2": _CO2}, _agro()


def _numbers(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return [float(item) for item in value.detach().reshape(-1)]
    if hasattr(value, "tolist"):
        raw = value.tolist()
        return [float(raw)] if not isinstance(raw, list) else [float(item) for item in raw]
    return [float(value)]


def _close(actual, expected):
    return abs(actual - expected) <= 1e-4 + 1e-4 * abs(expected)


def _run_pcse(n_days=None):
    crop, soil, site, agro = _inputs()
    rows = _weather_rows(n_days)
    model = Wofost81_PP(
        PcseParameterProvider(cropdata=crop, soildata=soil, sitedata=site),
        _CallableWeather(rows),
        agro,
        output_vars=list(_DAILY),
    )
    model.run_till(rows[-1]["DAY"])
    return model.get_output()


def _tensor_weather(rows):
    """Match the WOFOST 7.2 engine tests: weather drivers are tensors, dates stay dates."""
    dtype = ComputeConfig.get_dtype()
    device = ComputeConfig.get_device()
    converted = []
    for row in rows:
        item = {}
        for key, value in row.items():
            if key == "DAY":
                item[key] = value
            else:
                item[key] = torch.tensor(value, dtype=dtype, device=device)
        converted.append(item)
    return converted


def _run_diff(overrides=None, n_days=None):
    crop, soil, site, agro = _inputs()
    params = ParameterProvider(cropdata=crop, soildata=soil, sitedata=site)
    params.set_active_crop(_CROP_NAME, _VARIETY_NAME, "sowing", "harvest")
    for name, value in (overrides or {}).items():
        params[name] = value
    config = Configuration(
        CROP=Wofost81,
        SOIL=SoilModuleWrapper_PP,
        OUTPUT_VARS=list(_DAILY),
    )
    rows = _weather_rows(n_days)
    model = Engine(config)
    model.setup(params, iter(_tensor_weather(rows)), agro)
    model.run_till(rows[-1]["DAY"])
    return model.get_output()


def test_daily_outputs_match_pcse():
    """Every simulated day matches PCSE, including the fixed nitrogen pool."""
    ComputeConfig.set_dtype(torch.float64)
    ComputeConfig.set_device("cpu")
    reference = _run_pcse()
    model = _run_diff()
    assert len(reference) == len(model)
    for ref_day, diff_day in zip(reference, model, strict=True):
        assert ref_day["day"] == diff_day["day"]
        for name in _DAILY:
            ref_values = _numbers(ref_day[name])
            diff_values = _numbers(diff_day[name])
            assert len(ref_values) == len(diff_values), (name, ref_day["day"])
            for actual, expected in zip(diff_values, ref_values, strict=True):
                assert _close(actual, expected), (name, ref_day["day"], actual, expected)
        assert _numbers(ref_day["NAVAIL"]) == [100.0]
        assert _numbers(diff_day["NAVAIL"]) == [100.0]


def test_navail_is_republished_after_the_kiosk_flush():
    """The engine drops published states during integrate. touch() puts 100 back."""
    ComputeConfig.set_dtype(torch.float64)
    ComputeConfig.set_device("cpu")
    kiosk = VariableKiosk()
    module = N_PotentialProduction(dt.date(2010, 1, 1), kiosk, {})
    assert float(kiosk["NAVAIL"]) == 100.0

    kiosk.flush_states()
    assert "NAVAIL" not in kiosk

    module.integrate(dt.date(2010, 1, 2))
    assert float(module.states.NAVAIL) == 100.0
    assert float(kiosk["NAVAIL"]) == 100.0


class _LastDay:
    """Run the short window and return the final-day outputs."""

    def __call__(self, overrides):
        last = _run_diff(overrides, n_days=_SHORT_RUN)[-1]
        result = {}
        for name, value in last.items():
            if isinstance(value, torch.Tensor):
                result[name] = value
            elif value is not None and name == "TAGP":
                result[name] = torch.tensor(value, dtype=torch.float64)
        return result


def test_autograd_matches_numerical_gradient():
    """Above-ground biomass keeps a gradient with respect to leaf conversion."""
    ComputeConfig.set_dtype(torch.float64)
    ComputeConfig.set_device("cpu")
    crop, soil, site, _agro_reader = _inputs()
    baseline = ParameterProvider(cropdata=crop, soildata=soil, sitedata=site)
    baseline.set_active_crop(_CROP_NAME, _VARIETY_NAME, "sowing", "harvest")
    param = torch.nn.Parameter(torch.tensor(float(baseline["CVL"]), dtype=torch.float64))

    numerical = calculate_numerical_grad(lambda: _LastDay(), "CVL", param, "TAGP")
    loss = _LastDay()({"CVL": param})["TAGP"].sum()
    autograd = torch.autograd.grad(loss, param)[0]
    assert torch.isfinite(autograd).all()
    assert torch.any(autograd != 0)
    torch.testing.assert_close(numerical, autograd, rtol=1e-3, atol=1e-3)


def test_different_crops_and_locations_match_pcse():
    """Maize, wheat and barley at three sites, run as one batch, match single PCSE runs.

    Sites, seasons and start types come from three PCSE 7.2 potential-production files.
    """
    ComputeConfig.set_dtype(torch.float64)
    ComputeConfig.set_device("cpu")
    cases = {
        10: ("maize", "Grain_maize_201"),
        17: ("wheat", "Winter_wheat_101"),
        30: ("barley", "Spring_barley_301"),
    }
    data_dir = _WEATHER.parent
    runs = [get_test_data(data_dir / f"test_potentialproduction_wofost72_{n}.yaml") for n in cases]
    calendars = [list(r["AgroManagement"][0].values())[0]["CropCalendar"] for r in runs]
    crop, soil = YAMLCropDataProvider(Wofost81_PP), DummySoilDataProvider()
    site = {"CO2": _CO2}
    assert len({r["WeatherVariables"][0]["LAT"] for r in runs}) == len(runs)

    # References: one PCSE run per crop, on the weather and season of its file
    cropdata, references = [], []
    for run, calendar, (name, variety) in zip(runs, calendars, cases.values(), strict=True):
        crop.set_active_crop(name, variety)
        cropdata.append(dict(crop))
        calendar = calendar | {"crop_name": name, "variety_name": variety}
        rows = [r | {"DTEMP": 0.5 * (r["TEMP"] + r["TMAX"])} for r in run["WeatherVariables"]]
        model = Wofost81_PP(
            PcseParameterProvider(cropdata=crop, soildata=soil, sitedata=site),
            _CallableWeather([{k: v for k, v in r.items() if k != "SNOWDEPTH"} for r in rows]),
            [
                {
                    calendar["crop_start_date"]: {
                        "CropCalendar": calendar,
                        "TimedEvents": None,
                        "StateEvents": None,
                    }
                }
            ],
            output_vars=list(_DAILY),
        )
        model.run_till_terminate()
        references.append(model.get_output())
        assert references[-1][-1]["DVS"] == 2.0  # sanity check: the crop reaches maturity

    # Weather: (DAY, RUN), NaN outside each run's period, filled since a crop is not active
    # before its start and not compared after its end
    weather = (
        pd.concat({el: pd.DataFrame(r["WeatherVariables"]) for el, r in enumerate(runs)})
        .rename_axis(["RUN", None])
        .reset_index("RUN")
        .assign(DAY=lambda df: pd.to_datetime(df["DAY"]))
        .set_index(["DAY", "RUN"])
        .drop(columns="SNOWDEPTH")
        .to_xarray()
    )
    weather = weather.fillna(weather.mean("DAY"))

    # Parameters: batched over the runs, with AFGEN tables padded with (0, 0) pairs
    params = {}
    for name in cropdata[0]:
        values = [d[name] for d in cropdata]
        if name.endswith("TB"):
            length = max(map(len, values))
            values = [v + [0.0] * (length - len(v)) for v in values]
        params[name] = torch.tensor(values, dtype=torch.float64)
    params |= (
        dict(soil)
        | site
        | {
            "CROP_START_DATE": torch.tensor([c["crop_start_date"].toordinal() for c in calendars]),
            "CROP_START_TYPE": [c["crop_start_type"] for c in calendars],
            "CROP_END_TYPE": "maturity",
        }
    )

    first_day, last_day = (pd.Timestamp(d).date() for d in weather["DAY"].values[[0, -1]])
    engine = Engine(
        Configuration(CROP=Wofost81, SOIL=SoilModuleWrapper_PP, OUTPUT_VARS=list(_DAILY))
    )
    engine.setup(params, to_weather_data_iterator(weather), [{first_day: None}, {last_day: None}])
    engine.run_till_terminate()
    output = engine.get_output()
    days = [o["day"] for o in output]

    for el, reference in enumerate(references):
        for ref in reference:
            day = days.index(ref["day"])
            for name in _DAILY:
                if ref[name] is None:
                    continue
                actual = output[day][name].expand(len(runs))[el].item()
                assert _close(actual, ref[name]), (el, ref["day"], name, actual, ref[name])
