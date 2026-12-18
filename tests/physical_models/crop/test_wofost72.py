import datetime
import warnings
from unittest.mock import patch
import pandas as pd
import pytest
import torch
from pcse.base import SimulationObject
from pcse.base.variablekiosk import VariableKiosk
from pcse.models import Wofost72_PP
from diffwofost.ml_models.crop.partitioning import DVS_Partitioning_NN
from diffwofost.ml_models.crop.partitioning import PartitioningNN
from diffwofost.physical_models.config import Configuration
from diffwofost.physical_models.crop.partitioning import PartioningFactors
from diffwofost.physical_models.crop.wofost72 import Wofost72
from diffwofost.physical_models.engine import Engine
from diffwofost.physical_models.override import normalize_components
from diffwofost.physical_models.soil.classic_waterbalance import WaterbalanceFD
from diffwofost.physical_models.soil.classic_waterbalance import WaterbalancePP
from diffwofost.physical_models.test import EngineTestHelper
from diffwofost.physical_models.test import calculate_numerical_grad
from diffwofost.physical_models.test import get_test_data
from diffwofost.physical_models.test import prepare_engine_input
from diffwofost.physical_models.utils import _afgen_y_mask
from diffwofost.physical_models.weather import to_weather_data_iterator
from .. import phy_data_folder

wofost72_config = Configuration(
    CROP=Wofost72,
    SOIL=WaterbalancePP,
    OUTPUT_VARS=["DVS", "LAI", "RD", "TAGP", "TRA", "TWLV", "TWRT", "TWSO", "TWST"],
)

wofost72_fd_config = Configuration(
    CROP=Wofost72,
    SOIL=WaterbalanceFD,
    OUTPUT_VARS=[
        "DVS",
        "EVS",
        "LAI",
        "RD",
        "SM",
        "TAGP",
        "TRA",
        "TWLV",
        "TWRT",
        "TWSO",
        "TWST",
        "W",
        "WLOW",
        "WWLOW",
    ],
)

# All output variables used in the differentiable model for gradient tests (mirrors OUTPUT_VARS)
GRAD_OUTPUT_VARS = ["DVS", "LAI", "RD", "TAGP", "TRA", "TWLV", "TWRT", "TWSO", "TWST"]

# Parameters that are *directly* manipulated in wofost72.py
# When --full_wofost72_test is not supplied only these are tested
WOFOST72_DIRECT_PARAMS = frozenset({"CVL", "CVO", "CVR", "CVS"})


_wofost72_template_inputs = None


class RecordingComponent(SimulationObject):
    @property
    def payload(self):
        return self._payload

    def initialize(self, day, kiosk, payload, shape=None, label=None):
        self._day = day
        self._kiosk = kiosk
        self._payload = payload
        self._shape = shape
        self._label = label


class RecordingPartitioningComponent(RecordingComponent):
    def calc_rates(self, day, drv):
        return PartioningFactors(
            FR=torch.tensor(0.2),
            FL=torch.tensor(0.5),
            FS=torch.tensor(0.2),
            FO=torch.tensor(0.3),
        )


def get_test_diff_wofost72_model():
    # use a template input to avoid loading and processing the same YAML test data multiple
    # times across different tests, which can be time-consuming.
    global _wofost72_template_inputs
    if _wofost72_template_inputs is None:
        test_data_url = f"{phy_data_folder}/test_potentialproduction_wofost72_05.yaml"
        test_data = get_test_data(test_data_url)
        _wofost72_template_inputs = _build_wofost72_template_inputs(test_data)
    (crop_model_params_provider, weather_data_provider, agro_management_inputs, external_states) = (
        _wofost72_template_inputs
    )
    return DiffWofost72(
        crop_model_params_provider,
        weather_data_provider,
        agro_management_inputs,
        wofost72_config,
        external_states,
    )


def _build_wofost72_template_inputs(test_data):
    crop_model_params = [
        # Leaf dynamics
        "SPAN",
        "TDWI",
        "TBASE",
        "PERDL",
        "RGRLAI",
        "KDIFTB",
        "SLATB",
        # Phenology
        "TSUMEM",
        "TBASEM",
        "TEFFMX",
        "TSUM1",
        "TSUM2",
        "DLO",
        "DLC",
        "DVSI",
        "DVSEND",
        "DTSMTB",
        # Assimilation (KDIFTB already included above)
        "AMAXTB",
        "EFFTB",
        "TMPFTB",
        "TMNFTB",
        # Respiration
        "Q10",
        "RMR",
        "RML",
        "RMS",
        "RMO",
        "RFSETB",
        # Evapotranspiration (KDIFTB already included, IAIRDU already in root)
        "CFET",
        "DEPNR",
        "IAIRDU",
        "IOX",
        "CRAIRC",
        "SM0",
        "SMW",
        "SMFCF",
        # Root dynamics (TDWI already included)
        "RDI",
        "RRI",
        "RDMCR",
        "RDMSOL",
        "RDRRTB",
        # Stem dynamics (TDWI already included)
        "RDRSTB",
        "SSATB",
        # Storage organ dynamics
        "SPA",
        # Partitioning
        "FRTB",
        "FLTB",
        "FSTB",
        "FOTB",
        # Wofost72 top-level conversion factors
        "CVL",
        "CVO",
        "CVR",
        "CVS",
    ]
    return prepare_engine_input(test_data, crop_model_params)


class DiffWofost72(torch.nn.Module):
    def __init__(
        self,
        crop_model_params_provider,
        weather_data_provider,
        agro_management_inputs,
        config,
        external_states,
    ):
        super().__init__()
        self.crop_model_params_provider = crop_model_params_provider
        self.weather_data_provider = weather_data_provider
        self.agro_management_inputs = agro_management_inputs
        self.config = config
        self.external_states = external_states
        self.engine = EngineTestHelper(config=self.config)

    def forward(self, params_dict):
        # pass new value of parameters to the model
        for name, value in params_dict.items():
            self.crop_model_params_provider.set_override(name, value, check=False)

        engine = self.engine.setup(
            self.crop_model_params_provider,
            self.weather_data_provider,
            self.agro_management_inputs,
            self.external_states,
        )
        engine.run_till_terminate()
        results = engine.get_output()

        return {var: torch.stack([item[var] for item in results]) for var in GRAD_OUTPUT_VARS}


@pytest.mark.usefixtures("fast_mode")
class TestWofost72_PP:
    wofost72_data_urls = [
        f"{phy_data_folder}/test_potentialproduction_wofost72_{i:02d}.yaml"
        for i in range(1, 45)  # there are 44 test files
    ]

    @pytest.mark.parametrize("test_data_url", wofost72_data_urls)
    def test_wofost72_with_testengine(self, test_data_url, device):
        """EngineTestHelper and not Engine because it allows to specify `external_states`."""
        # prepare model input
        test_data = get_test_data(test_data_url)
        crop_model_params = ["SPAN", "TDWI", "TBASE", "PERDL", "RGRLAI"]
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = prepare_engine_input(test_data, crop_model_params)

        engine = EngineTestHelper(config=wofost72_config)
        engine.setup(
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        )
        engine.run_till_terminate()
        actual_results = engine.get_output()

        # get expected results from YAML test data
        expected_results, expected_precision = test_data["ModelResults"], test_data["Precision"]

        assert len(actual_results) == len(expected_results)
        for reference, model in zip(expected_results, actual_results, strict=False):
            assert reference["DAY"] == model["day"]
            # Verify output is on the correct device
            for var in expected_precision.keys():
                assert model[var].device.type == device, f"{var} should be on {device}"
            # Move to CPU for comparison if needed
            model_cpu = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in model.items()}
            assert all(
                abs(reference[var] - model_cpu[var]) < precision
                for var, precision in expected_precision.items()
            )

    @pytest.mark.parametrize(
        "param", ["TDWI", "SPAN", "RGRLAI", "TBASE", "PERDL", "KDIFTB", "SLATB", "TEMP"]
    )
    def test_wofost72_with_one_parameter_vector(self, param, device):
        # prepare model input
        test_data_url = f"{phy_data_folder}/test_potentialproduction_wofost72_05.yaml"
        test_data = get_test_data(test_data_url)
        crop_model_params = ["SPAN", "TDWI", "TBASE", "PERDL", "RGRLAI", "KDIFTB", "SLATB"]
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = prepare_engine_input(test_data, crop_model_params, meteo_range_checks=False)

        # Setting a vector (with one value) for the selected parameter
        if param == "TEMP":
            # Broadcast weather variable
            shape = (10,)

            def broadcast(wdp):
                for weather_data in wdp:
                    out = {}
                    for k, v in weather_data.items():
                        if isinstance(v, torch.Tensor):
                            out[k] = torch.broadcast_to(v, shape)
                        else:
                            out[k] = v
                    yield out

            weather_data_provider = broadcast(weather_data_provider)
        elif param in ["KDIFTB", "SLATB"]:
            # AfgenTrait parameters need to have shape (N, M)
            repeated = crop_model_params_provider[param].repeat(10, 1)
            crop_model_params_provider.set_override(param, repeated, check=False)
        else:
            repeated = crop_model_params_provider[param].repeat(10)
            crop_model_params_provider.set_override(param, repeated, check=False)

        engine = EngineTestHelper(config=wofost72_config)
        engine.setup(
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        )
        engine.run_till_terminate()
        actual_results = engine.get_output()

        # get expected results from YAML test data
        expected_results, expected_precision = test_data["ModelResults"], test_data["Precision"]

        assert len(actual_results) == len(expected_results)

        for reference, model in zip(expected_results, actual_results, strict=False):
            assert reference["DAY"] == model["day"]
            # Verify output is on the correct device
            for var in expected_precision.keys():
                assert model[var].device.type == device, f"{var} should be on {device}"
            # Move to CPU for comparison
            model_cpu = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in model.items()}
            assert all(
                all(abs(reference[var] - model_cpu[var]) < precision)
                for var, precision in expected_precision.items()
            )

    @pytest.mark.parametrize(
        "param,delta",
        [
            ("TDWI", 0.1),
            ("SPAN", 5),
            ("TBASE", 2.0),
            ("PERDL", 0.01),
            ("RGRLAI", 0.002),
            ("KDIFTB", 0.1),
            ("SLATB", 0.0005),
        ],
    )
    def test_wofost72_with_different_parameter_values(self, param, delta, device):
        # prepare model input
        test_data_url = f"{phy_data_folder}/test_potentialproduction_wofost72_05.yaml"
        test_data = get_test_data(test_data_url)
        crop_model_params = ["SPAN", "TDWI", "TBASE", "PERDL", "RGRLAI", "KDIFTB", "SLATB"]
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = prepare_engine_input(test_data, crop_model_params)

        # Setting a vector with multiple values for the selected parameter
        test_value = crop_model_params_provider[param]
        # We set the value for which test data are available as the last element
        if param in {"KDIFTB", "SLATB"}:
            # AfgenTrait parameters need to have shape (N, M)
            non_zeros_mask = test_value != 0
            param_vec = torch.stack([test_value + non_zeros_mask * delta, test_value])
        else:
            param_vec = torch.stack([test_value - delta, test_value + delta, test_value])
        crop_model_params_provider.set_override(param, param_vec, check=False)

        engine = EngineTestHelper(config=wofost72_config)
        engine.setup(
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        )
        engine.run_till_terminate()
        actual_results = engine.get_output()

        # get expected results from YAML test data
        expected_results, expected_precision = test_data["ModelResults"], test_data["Precision"]

        assert len(actual_results) == len(expected_results)

        for reference, model in zip(expected_results, actual_results, strict=False):
            assert reference["DAY"] == model["day"]
            # Verify output is on the correct device
            for var in expected_precision.keys():
                assert model[var].device.type == device, f"{var} should be on {device}"
            # Move to CPU for comparison
            model_cpu = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in model.items()}
            assert all(
                # The value for which test data are available is the last element
                abs(reference[var] - model_cpu[var][-1]) < precision
                for var, precision in expected_precision.items()
            )

    def test_wofost72_with_multiple_parameter_vectors(self, device):
        # prepare model input
        test_data_url = f"{phy_data_folder}/test_potentialproduction_wofost72_05.yaml"
        test_data = get_test_data(test_data_url)
        crop_model_params = ["SPAN", "TDWI", "TBASE", "PERDL", "RGRLAI", "KDIFTB", "SLATB"]
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = prepare_engine_input(test_data, crop_model_params)

        # Setting a vector (with one value) for multiple parameters simultaneously
        for param in ("TDWI", "SPAN", "RGRLAI", "TBASE", "PERDL", "KDIFTB", "SLATB"):
            if param in ("KDIFTB", "SLATB"):
                # AfgenTrait parameters need to have shape (N, M)
                repeated = crop_model_params_provider[param].repeat(10, 1)
            else:
                repeated = crop_model_params_provider[param].repeat(10)
            crop_model_params_provider.set_override(param, repeated, check=False)

        engine = EngineTestHelper(config=wofost72_config)
        engine.setup(
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        )
        engine.run_till_terminate()
        actual_results = engine.get_output()

        # get expected results from YAML test data
        expected_results, expected_precision = test_data["ModelResults"], test_data["Precision"]

        assert len(actual_results) == len(expected_results)

        for reference, model in zip(expected_results, actual_results, strict=False):
            assert reference["DAY"] == model["day"]
            assert all(
                all(abs(reference[var] - model[var]) < precision)
                for var, precision in expected_precision.items()
            )

    def test_wofost72_with_multiple_parameter_arrays(self, device):
        # prepare model input
        test_data_url = f"{phy_data_folder}/test_potentialproduction_wofost72_05.yaml"
        test_data = get_test_data(test_data_url)
        crop_model_params = ["SPAN", "TDWI", "TBASE", "PERDL", "RGRLAI", "KDIFTB", "SLATB"]
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = prepare_engine_input(test_data, crop_model_params, meteo_range_checks=False)

        # Setting an array with arbitrary shape (and one value)
        for param in ("RGRLAI", "TBASE", "PERDL", "KDIFTB", "SLATB"):
            if param in ("KDIFTB", "SLATB"):
                # AfgenTrait parameters need to have shape (N, M)
                repeated = crop_model_params_provider[param].repeat(30, 5, 1)
            else:
                repeated = crop_model_params_provider[param].broadcast_to((30, 5))
            crop_model_params_provider.set_override(param, repeated, check=False)

        engine = EngineTestHelper(config=wofost72_config)
        engine.setup(
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        )
        engine.run_till_terminate()
        actual_results = engine.get_output()

        # get expected results from YAML test data
        expected_results, expected_precision = test_data["ModelResults"], test_data["Precision"]

        assert len(actual_results) == len(expected_results)

        for reference, model in zip(expected_results, actual_results, strict=False):
            assert reference["DAY"] == model["day"]
            assert all(
                torch.all(abs(reference[var] - model[var]) < precision)
                for var, precision in expected_precision.items()
            )
            assert all(
                model[var].shape == (30, 5) for var in expected_precision.keys()
            )  # check the output shapes

    def test_wofost72_with_incompatible_parameter_vectors(self):
        # prepare model input
        test_data_url = f"{phy_data_folder}/test_potentialproduction_wofost72_05.yaml"
        test_data = get_test_data(test_data_url)
        crop_model_params = ["SPAN", "TDWI", "TBASE", "PERDL", "RGRLAI", "KDIFTB", "SLATB"]
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = prepare_engine_input(test_data, crop_model_params)

        # Setting a vector (with one value) for the TDWI and SPAN parameters,
        # but with different lengths
        crop_model_params_provider.set_override(
            "TDWI", crop_model_params_provider["TDWI"].repeat(10), check=False
        )
        crop_model_params_provider.set_override(
            "SPAN", crop_model_params_provider["SPAN"].repeat(5), check=False
        )

        engine = EngineTestHelper(config=wofost72_config)
        with pytest.raises(ValueError):
            engine.setup(
                crop_model_params_provider,
                weather_data_provider,
                agro_management_inputs,
                external_states,
            )

    def test_wofost72_with_incompatible_weather_parameter_vectors(self):
        # prepare model input
        test_data_url = f"{phy_data_folder}/test_potentialproduction_wofost72_05.yaml"
        test_data = get_test_data(test_data_url)
        crop_model_params = ["SPAN", "TDWI", "TBASE", "PERDL", "RGRLAI", "KDIFTB", "SLATB"]
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = prepare_engine_input(test_data, crop_model_params, meteo_range_checks=False)

        # Setting vectors with incompatible shapes: TDWI and TEMP
        crop_model_params_provider.set_override(
            "TDWI", crop_model_params_provider["TDWI"].repeat(10), check=False
        )

        shape = (5,)

        def broadcast(wdp):
            for weather_data in wdp:
                out = {}
                for k, v in weather_data.items():
                    if isinstance(v, torch.Tensor):
                        out[k] = torch.broadcast_to(v, shape)
                    else:
                        out[k] = v
                yield out

        weather_data_provider = broadcast(weather_data_provider)

        engine = EngineTestHelper(config=wofost72_config)
        with pytest.raises(ValueError):
            engine.setup(
                crop_model_params_provider,
                weather_data_provider,
                agro_management_inputs,
                external_states,
            )

    def test_wofost72_accepts_partitioning_override_from_configuration(self):
        test_data_url = f"{phy_data_folder}/test_potentialproduction_wofost72_05.yaml"
        test_data = get_test_data(test_data_url)
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = _build_wofost72_template_inputs(test_data)

        partition_model = PartitioningNN(hidden_size=8)
        hybrid_config = Configuration(
            CROP=Wofost72,
            CROP_COMPONENTS={
                "partitioning": {
                    "class": DVS_Partitioning_NN,
                    "model": partition_model,
                }
            },
            SOIL=WaterbalancePP,
            OUTPUT_VARS=["FR", "FL", "FS", "FO", "LAI"],
        )

        engine = EngineTestHelper(config=hybrid_config)
        engine.setup(
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        )
        engine.run_till_terminate()
        actual_results = engine.get_output()

        assert isinstance(engine.crop.part, DVS_Partitioning_NN)
        assert actual_results
        assert all(name in actual_results[0] for name in ["FR", "FL", "FS", "FO", "LAI"])

    def test_wofost72_accepts_component_overrides_for_all_modules(self):
        class MockKiosk(VariableKiosk):
            pass

        kiosk = MockKiosk()
        kiosk.update(
            {
                "DVS": torch.tensor(0.1),
                "TWLV": torch.tensor(40.0),
                "TWST": torch.tensor(30.0),
                "TWSO": torch.tensor(20.0),
                "TWRT": torch.tensor(10.0),
            }
        )

        parvalues = {
            "CVL": torch.tensor(1.0),
            "CVO": torch.tensor(1.0),
            "CVR": torch.tensor(1.0),
            "CVS": torch.tensor(1.0),
            "TDWI": torch.tensor(100.0),
        }
        component_models = {name: object() for name in Wofost72.COMPONENT_SPECS}
        component_overrides = {
            "phenology": {
                "class": RecordingComponent,
                "model": component_models["phenology"],
                "label": "phenology",
            },
            "partitioning": {
                "class": RecordingPartitioningComponent,
                "model": component_models["partitioning"],
                "label": "partitioning",
            },
            "assimilation": {
                "class": RecordingComponent,
                "model": component_models["assimilation"],
                "label": "assimilation",
            },
            "maintenance_respiration": {
                "class": RecordingComponent,
                "model": component_models["maintenance_respiration"],
                "label": "maintenance_respiration",
            },
            "evapotranspiration": {
                "class": RecordingComponent,
                "model": component_models["evapotranspiration"],
                "label": "evapotranspiration",
            },
            "root_dynamics": {
                "class": RecordingComponent,
                "model": component_models["root_dynamics"],
                "label": "root_dynamics",
            },
            "stem_dynamics": {
                "class": RecordingComponent,
                "model": component_models["stem_dynamics"],
                "label": "stem_dynamics",
            },
            "storage_organ_dynamics": {
                "class": RecordingComponent,
                "model": component_models["storage_organ_dynamics"],
                "label": "storage_organ_dynamics",
            },
            "leaf_dynamics": {
                "class": RecordingComponent,
                "model": component_models["leaf_dynamics"],
                "label": "leaf_dynamics",
            },
        }
        normalized_components = normalize_components(component_overrides, Wofost72.COMPONENT_SPECS)
        crop = Wofost72(
            datetime.date(2000, 1, 1),
            kiosk,
            parvalues,
            component_overrides=normalized_components,
        )

        assert crop.pheno.payload is component_models["phenology"]
        assert crop.pheno._label == "phenology"
        assert crop.part.payload is component_models["partitioning"]
        assert crop.part._label == "partitioning"
        assert crop.assim.payload is component_models["assimilation"]
        assert crop.assim._label == "assimilation"
        assert crop.mres.payload is component_models["maintenance_respiration"]
        assert crop.mres._label == "maintenance_respiration"
        assert crop.evtra.payload is component_models["evapotranspiration"]
        assert crop.evtra._label == "evapotranspiration"
        assert crop.ro_dynamics.payload is component_models["root_dynamics"]
        assert crop.ro_dynamics._label == "root_dynamics"
        assert crop.st_dynamics.payload is component_models["stem_dynamics"]
        assert crop.st_dynamics._label == "stem_dynamics"
        assert crop.so_dynamics.payload is component_models["storage_organ_dynamics"]
        assert crop.so_dynamics._label == "storage_organ_dynamics"
        assert crop.lv_dynamics.payload is component_models["leaf_dynamics"]
        assert crop.lv_dynamics._label == "leaf_dynamics"

    @pytest.mark.parametrize("test_data_url", wofost72_data_urls)
    def test_wofost72_against_pcse_pp(self, test_data_url):
        """Test that diffWOFOST Wofost72 gives the same results as PCSE Wofost72_PP."""
        # prepare model input
        test_data = get_test_data(test_data_url)
        crop_model_params = ["SPAN", "TDWI", "TBASE", "PERDL", "RGRLAI", "KDIFTB", "SLATB"]
        (crop_model_params_provider, weather_data_provider, agro_management_inputs, _) = (
            prepare_engine_input(test_data, crop_model_params, return_weather_data_provider=True)
        )

        # get expected results from YAML test data
        expected_results, expected_precision = test_data["ModelResults"], test_data["Precision"]

        with patch("pcse.crop.wofost72.Wofost72", Wofost72):
            model = Wofost72_PP(
                crop_model_params_provider, weather_data_provider, agro_management_inputs
            )
            model.run_till_terminate()
            actual_results = model.get_output()

            assert len(actual_results) == len(expected_results)

            for reference, model in zip(expected_results, actual_results, strict=False):
                assert reference["DAY"] == model["day"]
                assert all(
                    abs(reference[var] - model[var]) < precision
                    for var, precision in expected_precision.items()
                )

    def test_wofost72_with_different_crops_and_locations(self, device):
        # Grain maize, winter wheat and spring barley, each at its own location and with its own
        # season and start type, run as one batch and compared with the PCSE reference results.
        runs = [
            get_test_data(f"{phy_data_folder}/test_potentialproduction_wofost72_{n}.yaml")
            for n in (10, 17, 30)
        ]
        calendars = [list(r["AgroManagement"][0].values())[0]["CropCalendar"] for r in runs]
        assert len({c["crop_name"] for c in calendars}) == len(runs)
        assert len({r["WeatherVariables"][0]["LAT"] for r in runs}) == len(runs)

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
        # Vernalisation parameters are only given for winter wheat: NaN for the other crops,
        # which do not use them (IDSL < 2)
        names = set().union(*(r["ModelParameters"] for r in runs)) - {"CRPNAM"}
        params = {}
        for name in names:
            values = [r["ModelParameters"].get(name, float("nan")) for r in runs]
            if name.endswith("TB"):
                length = max(map(len, values))
                values = [v + [0.0] * (length - len(v)) for v in values]
            params[name] = torch.tensor(values, dtype=torch.float64, device=device)
        params |= {
            "CROP_START_DATE": torch.tensor(
                [c["crop_start_date"].toordinal() for c in calendars], device=device
            ),
            "CROP_START_TYPE": [c["crop_start_type"] for c in calendars],
            "CROP_END_TYPE": "maturity",
        }

        first_day, last_day = (pd.Timestamp(d).date() for d in weather["DAY"].values[[0, -1]])
        engine = Engine(config=wofost72_config)
        engine.setup(
            params,
            to_weather_data_iterator(weather),
            [{first_day: None}, {last_day: None}],
        )
        engine.run_till_terminate()
        output = engine.get_output()
        days = [o["day"] for o in output]

        for el, run in enumerate(runs):
            for ref in run["ModelResults"]:
                day = days.index(ref["DAY"])
                for var, precision in run["Precision"].items():
                    if ref[var] is None:
                        continue
                    sim = output[day][var][el].item()
                    assert abs(sim - ref[var]) < precision, (el, ref["DAY"], var, sim, ref[var])

    @pytest.mark.parametrize("start_type", ["sowing", "emergence"])
    def test_wofost72_with_staggered_crop_start_date(self, start_type, device):
        # Each element of a batch with different start dates must match the run
        # where the simulation itself starts on that date.
        test_data_url = f"{phy_data_folder}/test_potentialproduction_wofost72_05.yaml"
        params, weather, _, _ = prepare_engine_input(get_test_data(test_data_url), ["TDWI"])
        params = dict(params.items()) | {"CROP_START_TYPE": start_type, "CROP_END_TYPE": "maturity"}
        last_day = weather[-1]["DAY"]

        def run(first, **overrides):
            engine = Engine(config=wofost72_config)
            engine.setup(
                params | overrides,
                weather[first:],
                [{weather[first]["DAY"]: None}, {last_day: None}],
            )
            engine.run_till_terminate()
            results = engine.get_output()
            return {
                var: torch.stack([r[var] for r in results]).cpu()
                for var in wofost72_config.OUTPUT_VARS
            }

        offsets = [0, 10, 30]
        start_dates = torch.tensor([weather[i]["DAY"].toordinal() for i in offsets], device=device)
        batch = run(0, CROP_START_DATE=start_dates)
        for el, offset in enumerate(offsets):
            single = run(offset)
            for var in wofost72_config.OUTPUT_VARS:
                assert torch.all(torch.isfinite(batch[var][:, el])), var
                values = batch[var][offset:, el]
                n = min(len(values), len(single[var]))
                torch.testing.assert_close(values[:n], single[var][:n])
            # sanity check: the crop develops in the compared period
            assert single["DVS"][n - 1] > 1

    def test_wofost72_with_mixed_crop_start_type(self, device):
        # A batch mixing sowing and emergence starts must match, element by element,
        # the runs where all elements share the same start type.
        def run(start_type):
            test_data_url = f"{phy_data_folder}/test_potentialproduction_wofost72_05.yaml"
            test_data = get_test_data(test_data_url)
            (
                crop_model_params_provider,
                weather_data_provider,
                agro_management_inputs,
                external_states,
            ) = prepare_engine_input(test_data, ["TDWI"])
            tdwi = crop_model_params_provider["TDWI"].repeat(2)
            crop_model_params_provider.set_override("TDWI", tdwi, check=False)
            crop_model_params_provider.set_override("CROP_START_TYPE", start_type, check=False)
            engine = EngineTestHelper(config=wofost72_config)
            engine.setup(
                crop_model_params_provider,
                weather_data_provider,
                agro_management_inputs,
                external_states,
            )
            engine.run_till_terminate()
            results = engine.get_output()
            return {
                var: torch.stack([r[var] for r in results]).cpu()
                for var in wofost72_config.OUTPUT_VARS
            }

        mixed = run(["sowing", "emergence"])
        for el, start_type in enumerate(("sowing", "emergence")):
            uniform = run(start_type)
            for var in wofost72_config.OUTPUT_VARS:
                n = min(len(mixed[var]), len(uniform[var]))
                torch.testing.assert_close(mixed[var][:n, el], uniform[var][:n, el])
        # sanity check: the two start types really behave differently
        assert not torch.equal(mixed["DVS"][:, 0], mixed["DVS"][:, 1])


@pytest.mark.usefixtures("fast_mode")
class TestWofost72_WLP:
    wofost72_wlp_data_urls = [
        f"{phy_data_folder}/test_waterlimitedproduction_wofost72_{i:02d}.yaml"
        for i in range(1, 45)  # there are 44 test files
    ]

    @pytest.mark.parametrize("test_data_url", wofost72_wlp_data_urls)
    def test_wofost72_runs_with_waterbalance_fd(self, test_data_url, device):
        test_data = get_test_data(test_data_url)
        crop_model_params = ["SPAN", "TDWI", "TBASE", "PERDL", "RGRLAI", "SMFCF", "SMW", "SM0"]
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = prepare_engine_input(test_data, crop_model_params)

        engine = EngineTestHelper(config=wofost72_fd_config)
        engine.setup(
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        )
        engine.run_till_terminate()
        actual_results = engine.get_output()

        expected_results, expected_precision = test_data["ModelResults"], test_data["Precision"]

        assert isinstance(engine.soil, WaterbalanceFD)
        assert actual_results
        assert len(actual_results) == len(expected_results)

        for reference, model in zip(expected_results, actual_results, strict=False):
            assert reference["DAY"] == model["day"]
            for var in expected_precision.keys():
                assert model[var].device.type == device, f"{var} should be on {device}"
            model_cpu = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in model.items()}
            assert all(
                abs(reference[var] - model_cpu[var]) < precision
                for var, precision in expected_precision.items()
            )

    def test_wofost72_runs_with_waterbalance_fd_and_batched_parameters(self, device):
        test_data_url = f"{phy_data_folder}/test_waterlimitedproduction_wofost72_05.yaml"
        test_data = get_test_data(test_data_url)
        crop_model_params = ["SPAN", "TDWI", "TBASE", "PERDL", "RGRLAI", "SMFCF", "SMW", "SM0"]
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = prepare_engine_input(test_data, crop_model_params)

        for param in ("SPAN", "TDWI", "SMFCF", "SMW", "SM0"):
            crop_model_params_provider.set_override(
                param, crop_model_params_provider[param].repeat(3), check=False
            )

        engine = EngineTestHelper(config=wofost72_fd_config)
        engine.setup(
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        )
        engine.run_till_terminate()
        actual_results = engine.get_output()

        assert isinstance(engine.soil, WaterbalanceFD)
        assert actual_results
        assert all(
            actual_results[-1][name].shape == (3,) for name in wofost72_fd_config.OUTPUT_VARS
        )
        assert all(
            actual_results[-1][name].device.type == device
            for name in wofost72_fd_config.OUTPUT_VARS
        )


@pytest.mark.usefixtures("fast_mode")
class TestDiffWofost72Gradients:
    """Parametrized tests for gradient calculations in Wofost72.

    Tests ALL output variables (matching OUTPUT_VARS) against ALL differentiable
    crop parameters spanning every submodule (phenology, leaf dynamics, assimilation,
    respiration, evapotranspiration, root dynamics, stem dynamics, storage organ
    dynamics, partitioning, and top-level conversion factors).
    """

    # All output variables from wofost72_config (mirrors GRAD_OUTPUT_VARS)
    output_names = ["DVS", "LAI", "RD", "TAGP", "TRA", "TWLV", "TWRT", "TWSO", "TWST"]

    # All differentiable crop parameters across every submodule
    param_names = [
        # Leaf dynamics
        "TDWI",
        "SPAN",
        "RGRLAI",
        "TBASE",
        "PERDL",
        "KDIFTB",
        "SLATB",
        # Phenology
        "TSUMEM",
        "TBASEM",
        "TEFFMX",
        "TSUM1",
        "TSUM2",
        "DLO",
        "DLC",
        "DVSI",
        "DVSEND",
        "DTSMTB",
        # Assimilation (KDIFTB shared with leaf dynamics / evapotranspiration)
        "AMAXTB",
        "EFFTB",
        "TMPFTB",
        "TMNFTB",
        # Respiration
        "Q10",
        "RMR",
        "RML",
        "RMS",
        "RMO",
        "RFSETB",
        # Evapotranspiration
        "CFET",
        "DEPNR",
        "CRAIRC",
        "SMW",
        "SMFCF",
        "SM0",
        # Root dynamics
        "RDI",
        "RRI",
        "RDMCR",
        "RDMSOL",
        "RDRRTB",
        # Stem dynamics
        "RDRSTB",
        "SSATB",
        # Storage organ dynamics
        "SPA",
        # Partitioning
        "FRTB",
        "FLTB",
        "FSTB",
        "FOTB",
        # Wofost72 top-level conversion factors
        "CVL",
        "CVO",
        "CVR",
        "CVS",
    ]

    # Define parameter configurations (value, dtype)
    param_configs = {
        "single": {
            # Leaf dynamics
            "TDWI": (0.2, torch.float64),
            "SPAN": (30, torch.float64),
            "RGRLAI": (0.016, torch.float64),
            "TBASE": (3.0, torch.float64),
            "PERDL": (0.03, torch.float64),
            "KDIFTB": ([[0.0, 0.6, 2.0, 0.6]], torch.float64),
            "SLATB": ([[0.0, 0.002, 2.0, 0.002]], torch.float64),
            # Phenology
            "TSUMEM": (50.0, torch.float64),
            "TBASEM": (0.0, torch.float64),
            "TEFFMX": (35.0, torch.float64),
            "TSUM1": (500.0, torch.float64),
            "TSUM2": (600.0, torch.float64),
            "DLO": (0.5, torch.float64),
            "DLC": (0.5, torch.float64),
            "DVSI": (0.0, torch.float64),
            "DVSEND": (1.95, torch.float64),
            "DTSMTB": ([0.0, 0.0, 35.0, 35.0, 45.0, 35.0], torch.float64),
            # Assimilation
            "AMAXTB": ([[0.0, 30.0, 2.0, 30.0]], torch.float64),
            "EFFTB": ([[0.0, 0.0005, 40.0, 0.0005]], torch.float64),
            "TMPFTB": ([[0.0, 1.0, 40.0, 1.0]], torch.float64),
            "TMNFTB": ([[-10.0, 0.0, 0.0, 1.0, 10.0, 1.0]], torch.float64),
            # Respiration
            "Q10": (2.0, torch.float64),
            "RMR": (0.015, torch.float64),
            "RML": (0.03, torch.float64),
            "RMS": (0.02, torch.float64),
            "RMO": (0.01, torch.float64),
            "RFSETB": ([[-1.0, 1.0, 3.0, 0.75]], torch.float64),
            # Evapotranspiration
            "CFET": (1.0, torch.float64),
            "DEPNR": (2.0, torch.float64),
            "CRAIRC": (0.06, torch.float64),
            "SMW": (0.15, torch.float64),
            "SMFCF": (0.29, torch.float64),
            "SM0": (0.40, torch.float64),
            # Root dynamics
            "RDI": (10.0, torch.float64),
            "RRI": (2.25, torch.float64),
            "RDMCR": (121.0, torch.float64),
            "RDMSOL": (121.0, torch.float64),
            "RDRRTB": ([[0.0, 0.0, 1.5, 0.02]], torch.float64),
            # Stem dynamics
            "RDRSTB": ([[0.0, 0.0, 1.5, 0.025, 2.1, 0.05]], torch.float64),
            "SSATB": ([[0.0, 0.0003, 2.0, 0.0003]], torch.float64),
            # Storage organ dynamics
            "SPA": (0.01, torch.float64),
            # Partitioning
            # FLTB+FSTB+FOTB must sum to 1.0 at EVERY DVS for both the TDWI
            # conservation check (initialize) and the carbon-balance check (calc_rates)
            "FRTB": ([[0.0, 0.3, 2.0, 0.1]], torch.float64),
            "FLTB": (
                [[0.0, 0.85, 1.0, 0.5, 1.3, 0.05, 1.57, 0.05, 1.92, 0.05, 2.0, 0.05]],
                torch.float64,
            ),
            "FSTB": (
                [[0.0, 0.15, 1.0, 0.5, 1.3, 0.10, 1.57, 0.10, 1.92, 0.05, 2.0, 0.05]],
                torch.float64,
            ),
            "FOTB": (
                [[0.0, 0.00, 1.0, 0.0, 1.3, 0.85, 1.57, 0.85, 1.92, 0.90, 2.0, 0.90]],
                torch.float64,
            ),
            # Wofost72 top-level conversion factors
            "CVL": (0.72, torch.float64),
            "CVO": (0.80, torch.float64),
            "CVR": (0.72, torch.float64),
            "CVS": (0.69, torch.float64),
        },
        "tensor": {
            # Leaf dynamics
            "TDWI": ([0.1, 0.2, 0.3], torch.float64),
            "SPAN": ([25, 30, 35], torch.float64),
            "RGRLAI": ([-10, 0.08, 1], torch.float64),
            "TBASE": ([-5, 0, 3.0], torch.float64),
            "PERDL": ([-10, 0.1, 15], torch.float64),
            "KDIFTB": (
                [[0.0, 0.5, 10.0, 1.0], [0.0, 0.6, 12.0, 1.2], [0.0, 0.4, 8.0, 0.8]],
                torch.float64,
            ),
            "SLATB": (
                [
                    [0.0, 0.002031, 0.5, 0.002031, 2.0, 0.002031],
                    [0.0, 0.0025, 0.6, 0.0025, 2.5, 0.0025],
                    [0.0, 0.0015, 0.4, 0.0015, 1.5, 0.0015],
                ],
                torch.float64,
            ),
            # Phenology
            "TSUMEM": ([45.0, 50.0, 55.0], torch.float64),
            "TBASEM": ([-2.0, 0.0, 2.0], torch.float64),
            "TEFFMX": ([32.0, 35.0, 38.0], torch.float64),
            "TSUM1": ([450.0, 500.0, 550.0], torch.float64),
            "TSUM2": ([550.0, 600.0, 650.0], torch.float64),
            "DLO": ([0.4, 0.5, 0.6], torch.float64),
            "DLC": ([0.4, 0.5, 0.6], torch.float64),
            "DVSI": ([0.0, 0.0, 0.0], torch.float64),
            "DVSEND": ([1.85, 1.9, 1.98], torch.float64),
            "DTSMTB": (
                [
                    [0, 0, 15, 8, 30, 18],
                    [0, 0, 5, 9, 10, 19],
                    [0, 0, 25, 1, 30, 20],
                ],
                torch.float64,
            ),
            # Assimilation
            "AMAXTB": (
                [[0.0, 28.0, 2.0, 28.0], [0.0, 30.0, 2.0, 30.0], [0.0, 32.0, 2.0, 32.0]],
                torch.float64,
            ),
            "EFFTB": (
                [
                    [0.0, 0.00045, 40.0, 0.00045],
                    [0.0, 0.00050, 40.0, 0.00050],
                    [0.0, 0.00055, 40.0, 0.00055],
                ],
                torch.float64,
            ),
            "TMPFTB": (
                [[0.0, 0.9, 40.0, 0.9], [0.0, 1.0, 40.0, 1.0], [0.0, 1.1, 40.0, 1.1]],
                torch.float64,
            ),
            "TMNFTB": (
                [
                    [-10.0, 0.0, 0.0, 0.9, 10.0, 0.9],
                    [-10.0, 0.0, 0.0, 1.0, 10.0, 1.0],
                    [-10.0, 0.0, 0.0, 1.1, 10.0, 1.1],
                ],
                torch.float64,
            ),
            # Respiration
            "Q10": ([1.5, 2.0, 2.5], torch.float64),
            "RMR": ([0.01, 0.015, 0.02], torch.float64),
            "RML": ([0.02, 0.03, 0.04], torch.float64),
            "RMS": ([0.01, 0.02, 0.03], torch.float64),
            "RMO": ([0.005, 0.01, 0.02], torch.float64),
            "RFSETB": (
                [[-1.0, 1.0, 3.0, 0.70], [-1.0, 1.0, 3.0, 0.75], [-1.0, 1.0, 3.0, 0.80]],
                torch.float64,
            ),
            # Evapotranspiration
            "CFET": ([0.8, 1.0, 1.2], torch.float64),
            "DEPNR": ([1.0, 2.0, 4.0], torch.float64),
            "CRAIRC": ([0.04, 0.06, 0.08], torch.float64),
            "SMW": ([0.12, 0.15, 0.18], torch.float64),
            "SMFCF": ([0.26, 0.29, 0.32], torch.float64),
            "SM0": ([0.37, 0.40, 0.43], torch.float64),
            # Root dynamics
            "RDI": ([9.0, 10.0, 11.0], torch.float64),
            "RRI": ([2.0, 2.25, 2.5], torch.float64),
            "RDMCR": ([110.0, 121.0, 130.0], torch.float64),
            "RDMSOL": ([110.0, 121.0, 130.0], torch.float64),
            "RDRRTB": ([[0.0, 0.0, 1.5, 0.02], [0.0, 0.0, 1.6, 0.03]], torch.float64),
            # Stem dynamics
            "RDRSTB": (
                [
                    [0.0, 0.0, 1.5, 0.020, 2.1, 0.045],
                    [0.0, 0.0, 1.5, 0.025, 2.1, 0.050],
                    [0.0, 0.0, 1.5, 0.030, 2.1, 0.055],
                ],
                torch.float64,
            ),
            "SSATB": (
                [
                    [0.0, 0.00025, 2.0, 0.00025],
                    [0.0, 0.00030, 2.0, 0.00030],
                    [0.0, 0.00035, 2.0, 0.00035],
                ],
                torch.float64,
            ),
            # Storage organ dynamics
            "SPA": ([0.01, 0.02, 0.03], torch.float64),
            # Partitioning
            "FRTB": (
                [[0.0, 0.3, 2.0, 0.1], [0.0, 0.4, 2.0, 0.2], [0.0, 0.2, 2.0, 0.05]],
                torch.float64,
            ),
            # Each of FLTB, FSTB, FOTB must use the exact same knot structure as
            # the YAML file so FL+FS+FO=1 holds at every interpolated DVS during the
            # full simulation run
            "FLTB": (
                [
                    [0.0, 0.85, 1.0, 0.5, 1.3, 0.05, 1.57, 0.05, 1.92, 0.05, 2.0, 0.05],
                    [0.0, 0.85, 1.0, 0.5, 1.3, 0.05, 1.57, 0.05, 1.92, 0.05, 2.0, 0.05],
                    [0.0, 0.85, 1.0, 0.5, 1.3, 0.05, 1.57, 0.05, 1.92, 0.05, 2.0, 0.05],
                ],
                torch.float64,
            ),
            "FSTB": (
                [
                    [0.0, 0.15, 1.0, 0.5, 1.3, 0.10, 1.57, 0.10, 1.92, 0.05, 2.0, 0.05],
                    [0.0, 0.15, 1.0, 0.5, 1.3, 0.10, 1.57, 0.10, 1.92, 0.05, 2.0, 0.05],
                    [0.0, 0.15, 1.0, 0.5, 1.3, 0.10, 1.57, 0.10, 1.92, 0.05, 2.0, 0.05],
                ],
                torch.float64,
            ),
            "FOTB": (
                [
                    [0.0, 0.00, 1.0, 0.0, 1.3, 0.85, 1.57, 0.85, 1.92, 0.90, 2.0, 0.90],
                    [0.0, 0.00, 1.0, 0.0, 1.3, 0.85, 1.57, 0.85, 1.92, 0.90, 2.0, 0.90],
                    [0.0, 0.00, 1.0, 0.0, 1.3, 0.85, 1.57, 0.85, 1.92, 0.90, 2.0, 0.90],
                ],
                torch.float64,
            ),
            # Wofost72 top-level conversion factors
            "CVL": ([0.68, 0.72, 0.76], torch.float64),
            "CVO": ([0.76, 0.80, 0.84], torch.float64),
            "CVR": ([0.68, 0.72, 0.76], torch.float64),
            "CVS": ([0.65, 0.69, 0.73], torch.float64),
        },
    }

    # Define which parameter-output pairs should have gradients.
    # Derived from individual-module gradient tests, projected onto WOFOST72 outputs.
    # Format: {param_name: [list of outputs that should have gradients]}
    gradient_mapping = {
        # --- Leaf dynamics ---
        # TDWI sets initial DM for all organs → affects every biomass output
        "TDWI": ["LAI", "TWLV", "TAGP", "TWSO", "TWST", "TWRT", "TRA"],
        "SPAN": ["LAI", "TRA", "TWLV", "TWST", "TWSO", "TWRT", "TAGP"],
        "RGRLAI": ["LAI", "TRA", "TWLV", "TWST", "TWSO", "TWRT", "TAGP"],
        "TBASE": ["LAI", "TRA", "TWLV", "TWST", "TWSO", "TWRT", "TAGP"],
        "PERDL": ["LAI", "TRA", "TWLV", "TWST", "TWSO", "TWRT", "TAGP"],
        # KDIFTB used in assimilation (PGASS) and evapotranspiration (TRA)
        "KDIFTB": ["LAI", "TAGP", "TWLV", "TWSO", "TWST", "TWRT", "TRA"],
        "SLATB": ["LAI", "TRA", "TWLV", "TWST", "TWSO", "TWRT", "TAGP"],
        # --- Phenology ---
        # Phenology params drive DVS via temperature-sum accumulation
        "TSUMEM": ["DVS", "LAI", "TAGP", "TRA", "TWLV", "TWRT", "TWSO", "TWST"],
        "TBASEM": ["DVS", "LAI", "TAGP", "TRA", "TWLV", "TWRT", "TWSO", "TWST"],
        "TEFFMX": ["DVS", "LAI", "TAGP", "TRA", "TWLV", "TWRT", "TWSO", "TWST"],
        "TSUM1": ["DVS", "LAI", "TAGP", "TRA", "TWLV", "TWRT", "TWSO", "TWST"],
        "TSUM2": ["DVS", "LAI", "TAGP", "TRA", "TWLV", "TWRT", "TWSO", "TWST"],
        "DLO": ["DVS", "LAI", "TAGP", "TRA", "TWLV", "TWRT", "TWSO", "TWST"],
        "DLC": ["DVS", "LAI", "TAGP", "TRA", "TWLV", "TWRT", "TWSO", "TWST"],
        "DVSEND": ["DVS", "LAI", "TAGP", "TRA", "TWLV", "TWRT", "TWSO", "TWST"],
        "DTSMTB": ["DVS", "LAI", "TAGP", "TRA", "TWLV", "TWRT", "TWSO", "TWST"],
        # --- Assimilation ---
        # PGASS → GASS → ASRC → DMI distributed to all organs via partitioning
        "AMAXTB": ["LAI", "TRA", "TAGP", "TWLV", "TWSO", "TWST", "TWRT"],
        "EFFTB": ["LAI", "TRA", "TAGP", "TWLV", "TWSO", "TWST", "TWRT"],
        "TMPFTB": ["LAI", "TRA", "TAGP", "TWLV", "TWSO", "TWST", "TWRT"],
        "TMNFTB": ["LAI", "TRA", "TAGP", "TWLV", "TWSO", "TWST", "TWRT"],
        # --- Respiration ---
        # MRES subtracted from GASS → ASRC → DMI to all organs; RFSETB scales MRES
        "Q10": ["LAI", "TRA", "TAGP", "TWLV", "TWSO", "TWST", "TWRT"],
        "RMR": ["LAI", "TRA", "TAGP", "TWLV", "TWSO", "TWST", "TWRT"],
        "RML": ["LAI", "TRA", "TAGP", "TWLV", "TWSO", "TWST", "TWRT"],
        "RMS": ["LAI", "TRA", "TAGP", "TWLV", "TWSO", "TWST", "TWRT"],
        "RMO": ["LAI", "TRA", "TAGP", "TWLV", "TWSO", "TWST", "TWRT"],
        "RFSETB": ["LAI", "TRA", "TAGP", "TWLV", "TWSO", "TWST", "TWRT"],
        # --- Evapotranspiration ---
        # In potential production (WaterbalancePP) these govern TRA only
        "CFET": ["TRA"],
        "DEPNR": ["TRA"],
        "CRAIRC": ["TRA"],
        "SMW": ["TRA"],
        "SMFCF": ["TRA"],
        "SM0": ["TRA"],
        # --- Root dynamics ---
        "RDI": ["RD"],
        "RRI": ["RD"],
        "RDMCR": ["RD"],
        "RDMSOL": ["RD"],
        "RDRRTB": ["TWRT", "LAI", "TWLV", "TWST", "TWSO", "TAGP", "TRA"],
        # --- Stem dynamics ---
        "RDRSTB": ["TWST", "LAI", "TRA", "TWLV", "TWSO", "TWRT", "TAGP"],
        "SSATB": ["LAI", "TRA", "TWLV", "TWST", "TWSO", "TWRT", "TAGP"],  # SAI is part of LAI
        # --- Storage organ dynamics ---
        "SPA": ["LAI", "TRA", "TWLV", "TWST", "TWSO", "TWRT", "TAGP"],  # PAI is part of LAI
        # --- Partitioning ---
        # Each table controls DM allocation to the respective organ
        # FR appears in ADMI=(1-FR)*DMI and CVF → all organs affected
        "FRTB": ["TWRT", "TWLV", "LAI", "TWST", "TWSO", "TAGP", "TRA"],
        # FL/FS/FO each appear in CVF → DMI changes affect all organs
        "FLTB": ["TWLV", "LAI", "TWST", "TWSO", "TWRT", "TAGP", "TRA"],
        "FSTB": ["TWST", "TWLV", "LAI", "TWSO", "TWRT", "TAGP", "TRA"],
        "FOTB": ["TWSO", "TAGP", "TWLV", "LAI", "TWST", "TWRT", "TRA"],
        # --- Wofost72 top-level conversion factors ---
        # CVx = assimilate→dry-matter conversion; affects the growth of each organ
        # Each CVx appears in CVF = 1/((FL/CVL+FS/CVS+FO/CVO)*(1-FR)+FR/CVR) → all organs
        "CVL": ["TWLV", "TAGP", "LAI", "TWST", "TWSO", "TWRT", "TRA"],
        "CVO": ["TWSO", "TAGP", "TWLV", "LAI", "TWST", "TWRT", "TRA"],
        "CVR": ["TWRT", "TWLV", "LAI", "TWST", "TWSO", "TAGP", "TRA"],
        "CVS": ["TWST", "TAGP", "TWLV", "LAI", "TWSO", "TWRT", "TRA"],
    }

    # Generate all combinations of (param, output) and classify them
    gradient_params = []
    no_gradient_params = []
    for param_name in param_names:
        for output_name in output_names:
            if output_name in gradient_mapping.get(param_name, []):
                gradient_params.append((param_name, output_name))
            else:
                no_gradient_params.append((param_name, output_name))

    # Fixture that restricts tests to WOFOST72_DIRECT_PARAMS unless the
    # --full_wofost72_test CLI flag is passed.
    @pytest.fixture(autouse=True)
    def skip_unless_full_test(self, request):
        """Skip tests for non-direct wofost72 parameters unless --full_wofost72_test is set."""
        if request.config.getoption("--full_wofost72_test", default=False):
            return  # run everything
        if not hasattr(request.node, "callspec"):
            return  # no parametrize → nothing to filter
        param_name = request.node.callspec.params.get("param_name")
        if param_name is not None and param_name not in WOFOST72_DIRECT_PARAMS:
            pytest.skip(
                f"Skipping '{param_name}': not a wofost72-direct parameter. "
                "Pass --full_wofost72_test to run the complete suite."
            )

    @pytest.mark.parametrize("param_name,output_name", no_gradient_params)
    @pytest.mark.parametrize("config_type", ["single", "tensor"])
    def test_no_gradients(self, param_name, output_name, config_type, device):
        """Test cases where parameters should not have gradients for specific outputs."""
        model = get_test_diff_wofost72_model()
        value, dtype = self.param_configs[config_type][param_name]
        param = torch.nn.Parameter(torch.tensor(value, dtype=dtype, device=device))
        output = model({param_name: param})
        loss = output[output_name].sum()
        # print(f"Testing no gradients for param '{param_name}' w.r.t. output '{output_name}'")
        # print(f"Output value: {output[output_name].data}, Loss: {loss.data},"
        #       f" Requires grad: {loss.requires_grad}")

        # If the output is fully disconnected from `param`, `loss` will not
        # require gradients and `torch.autograd.grad()` would raise. In that
        # case the correct result is "no gradient".
        if not loss.requires_grad:
            grads = None
        else:
            grads = torch.autograd.grad(loss, param, retain_graph=True, allow_unused=True)[0]
        if grads is not None:
            assert torch.all((grads == 0) | torch.isnan(grads)), (
                f"Gradient for {param_name} w.r.t. {output_name} should be zero or NaN"
            )

    @pytest.mark.parametrize("param_name,output_name", gradient_params)
    @pytest.mark.parametrize("config_type", ["single", "tensor"])
    def test_gradients_forward_backward_match(self, param_name, output_name, config_type, device):
        """Test that forward and backward gradients match for parameter-output pairs."""
        model = get_test_diff_wofost72_model()
        value, dtype = self.param_configs[config_type][param_name]
        param = torch.nn.Parameter(torch.tensor(value, dtype=dtype, device=device))
        output = model({param_name: param})
        loss = output[output_name].sum()

        # this is ∂loss/∂param
        # this is called forward gradient here because it is calculated without backpropagation.
        grads = torch.autograd.grad(loss, param, retain_graph=True)[0]

        assert grads is not None, f"Gradients for {param_name} should not be None"

        param.grad = None  # clear any existing gradient
        loss.backward()

        # this is ∂loss/∂param calculated using backpropagation
        grad_backward = param.grad

        assert grad_backward is not None, f"Backward gradients for {param_name} should not be None"
        assert torch.all(grad_backward == grads), (
            f"Forward and backward gradients for {param_name} should match"
        )

    @pytest.mark.parametrize("param_name,output_name", gradient_params)
    @pytest.mark.parametrize("config_type", ["single", "tensor"])
    def test_gradients_numerical(self, param_name, output_name, config_type, device):
        """Test that analytical gradients match numerical gradients."""
        value, _ = self.param_configs[config_type][param_name]

        # we pass `param` and not `param.data` because we want `requires_grad=True`
        # for parameter `SPAN`
        param = torch.nn.Parameter(torch.tensor(value, dtype=torch.float64, device=device))
        numerical_grad = calculate_numerical_grad(
            lambda: get_test_diff_wofost72_model(), param_name, param, output_name
        )

        model = get_test_diff_wofost72_model()
        output = model({param_name: param})
        loss = output[output_name].sum()

        # this is ∂loss/∂param, for comparison with numerical gradient
        grads = torch.autograd.grad(loss, param, retain_graph=True)[0]

        # for span, the numerical gradient can't be equal to the pytorch one
        # because we are using STE method
        if param_name != "SPAN":
            # [!] For AfgenTrait table params the x-coordinates are
            # non-smooth: shifting by ±delta can flip which piecewise interval
            # a query lands in, a discrete jump that autograd cannot see through
            # searchsorted. Only compare the y-coordinate (value) entries.
            # Notice that in the other modules, this issue could be solved using
            # specific numerical values that avoid the non-smooth points, but
            # wofost72 has too many constraints that make it impossible to find such values.
            _afgen_params = {
                "SLATB",
                "KDIFTB",
                "AMAXTB",
                "EFFTB",
                "TMPFTB",
                "TMNFTB",
                "RFSETB",
                "FRTB",
                "FLTB",
                "FSTB",
                "FOTB",
                "RDRRTB",
                "RDRSTB",
                "SSATB",
                "DTSMTB",
            }
            if param_name in _afgen_params:
                param_t = torch.tensor(value, dtype=torch.float64)
                if param_t.dim() > 1:
                    mask = torch.stack(
                        [_afgen_y_mask(param_t[i]).bool() for i in range(param_t.shape[0])]
                    ).cpu()
                else:
                    mask = _afgen_y_mask(param_t).bool().cpu()
                torch.testing.assert_close(
                    numerical_grad.detach().cpu()[mask],
                    grads.detach().cpu()[mask],
                    rtol=1e-3,
                    atol=1e-3,
                )
            else:
                torch.testing.assert_close(
                    numerical_grad.detach().cpu(),
                    grads.detach().cpu(),
                    rtol=1e-3,
                    atol=1e-3,
                )

        # Warn if gradient is zero (but this shouldn't happen for gradient_params)
        if torch.all(grads == 0):
            warnings.warn(
                f"Gradient for parameter '{param_name}' with respect to output "
                + f"'{output_name}' is zero: {grads.data}",
                UserWarning,
            )
