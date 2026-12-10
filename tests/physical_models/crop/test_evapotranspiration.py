import datetime
import warnings
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
from pcse.base.parameter_providers import ParameterProvider
from pcse.base.variablekiosk import VariableKiosk
from pcse.models import Wofost72_PP
from diffwofost.physical_models.config import ComputeConfig
from diffwofost.physical_models.config import Configuration
from diffwofost.physical_models.crop.evapotranspiration import Evapotranspiration
from diffwofost.physical_models.crop.evapotranspiration import EvapotranspirationCO2
from diffwofost.physical_models.crop.evapotranspiration import EvapotranspirationCO2Layered
from diffwofost.physical_models.crop.evapotranspiration import EvapotranspirationWrapper
from diffwofost.physical_models.test import EngineTestHelper
from diffwofost.physical_models.test import calculate_numerical_grad
from diffwofost.physical_models.test import get_test_data
from diffwofost.physical_models.test import prepare_engine_input
from .. import phy_data_folder

evapotranspiration_config = Configuration(
    CROP=EvapotranspirationWrapper,
    OUTPUT_VARS=["EVSMX", "EVWMX", "TRAMX", "TRA", "RFTRA"],
)


def _augment_params_for_variant(crop_model_params_provider, variant: str, device: str):
    """Augment parameters to enable specific evapotranspiration variant.

    Args:
        crop_model_params_provider: Base parameter provider
        variant: One of 'base', 'co2', or 'layered'
        device: The device to create tensors on
    """
    if variant == "base":
        # No augmentation needed
        return
    elif variant == "co2":
        # Add CO2 parameters to enable EvapotranspirationCO2
        crop_model_params_provider.set_override(
            "CO2", torch.tensor(360.0, dtype=torch.float64, device=device), check=False
        )
        crop_model_params_provider.set_override(
            "CO2TRATB",
            torch.tensor([0.0, 1.0, 1000.0, 0.5], dtype=torch.float64, device=device),
            check=False,
        )
    elif variant == "layered":
        # Add CO2 and soil_profile to enable EvapotranspirationCO2Layered
        crop_model_params_provider.set_override(
            "CO2", torch.tensor(360.0, dtype=torch.float64, device=device), check=False
        )
        crop_model_params_provider.set_override(
            "CO2TRATB",
            torch.tensor([0.0, 1.0, 1000.0, 0.5], dtype=torch.float64, device=device),
            check=False,
        )
        # Create a simple two-layer soil profile using existing soil parameters
        smw = crop_model_params_provider["SMW"]
        smfcf = crop_model_params_provider["SMFCF"]
        sm0 = crop_model_params_provider["SM0"]
        crairc = crop_model_params_provider["CRAIRC"]

        # Convert to Python scalars if they are tensors
        smw_val = float(smw.item() if isinstance(smw, torch.Tensor) else smw)
        smfcf_val = float(smfcf.item() if isinstance(smfcf, torch.Tensor) else smfcf)
        sm0_val = float(sm0.item() if isinstance(sm0, torch.Tensor) else sm0)
        crairc_val = float(crairc.item() if isinstance(crairc, torch.Tensor) else crairc)

        soil_profile = [
            SimpleNamespace(
                SMW=smw_val, SMFCF=smfcf_val, SM0=sm0_val, CRAIRC=crairc_val, Thickness=10.0
            ),
            SimpleNamespace(
                SMW=smw_val, SMFCF=smfcf_val, SM0=sm0_val, CRAIRC=crairc_val, Thickness=20.0
            ),
        ]
        crop_model_params_provider.set_override("soil_profile", soil_profile, check=False)


def get_test_diff_evapotranspiration_model(device: str = "cpu"):
    test_data_url = f"{phy_data_folder}/test_transpiration_wofost72_05.yaml"
    test_data = get_test_data(test_data_url)
    crop_model_params = [
        "CFET",
        "DEPNR",
        "KDIFTB",
        "IAIRDU",
        "IOX",
        "CRAIRC",
        "SM0",
        "SMW",
        "SMFCF",
    ]
    (crop_model_params_provider, weather_data_provider, agro_management_inputs, external_states) = (
        prepare_engine_input(test_data, crop_model_params, meteo_range_checks=False, device=device)
    )
    return DiffEvapotranspiration(
        crop_model_params_provider,
        weather_data_provider,
        agro_management_inputs,
        evapotranspiration_config,
        external_states,
        device=device,
    )


class DiffEvapotranspiration(torch.nn.Module):
    def __init__(
        self,
        crop_model_params_provider,
        weather_data_provider,
        agro_management_inputs,
        config,
        external_states,
        device: str = "cpu",
    ):
        super().__init__()
        self.crop_model_params_provider = crop_model_params_provider
        self.weather_data_provider = weather_data_provider
        self.agro_management_inputs = agro_management_inputs
        self.config = config
        self.external_states = external_states
        self.device = device
        self.engine = EngineTestHelper(config=self.config)

    def forward(self, params_dict: dict[str, torch.Tensor]):
        for name, value in params_dict.items():
            if isinstance(value, torch.Tensor) and value.device.type != self.device:
                value = value.to(self.device)
            self.crop_model_params_provider.set_override(name, value, check=False)

        engine = self.engine.setup(
            self.crop_model_params_provider,
            self.weather_data_provider,
            self.agro_management_inputs,
            self.external_states,
        )
        engine.run_till_terminate()
        results = engine.get_output()
        return {
            var: torch.stack([item[var] for item in results])
            for var in ["EVSMX", "EVWMX", "TRAMX", "TRA", "RFTRA"]
        }


@pytest.mark.usefixtures("fast_mode")
class TestEvapotranspiration:
    transpiration_data_urls = [
        f"{phy_data_folder}/test_transpiration_wofost72_{i:02d}.yaml" for i in range(1, 45)
    ]

    wofost72_data_urls = [
        f"{phy_data_folder}/test_potentialproduction_wofost72_{i:02d}.yaml" for i in range(1, 45)
    ]

    @pytest.mark.parametrize("test_data_url", transpiration_data_urls)
    @pytest.mark.parametrize("variant", ["base", "co2", "layered"])
    def test_evapotranspiration_with_testengine(self, test_data_url, variant, device):
        test_data = get_test_data(test_data_url)
        crop_model_params = [
            "CFET",
            "DEPNR",
            "KDIFTB",
            "IAIRDU",
            "IOX",
            "CRAIRC",
            "SM0",
            "SMW",
            "SMFCF",
        ]
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = prepare_engine_input(
            test_data, crop_model_params, meteo_range_checks=False, device=device
        )

        # Augment parameters based on variant to test different implementations
        _augment_params_for_variant(crop_model_params_provider, variant, device)

        # For layered variant, also need to augment external_states with SM as a list and RD
        if variant == "layered":
            # Convert SM to a 2-layer list structure for each state dict
            for state_dict in external_states:
                if "SM" in state_dict:
                    sm_val = state_dict["SM"]
                    state_dict["SM"] = [sm_val, sm_val]
                # Add RD (rooting depth) if not present - use a simple default of 30 cm
                if "RD" not in state_dict:
                    state_dict["RD"] = torch.tensor(30.0, dtype=torch.float64, device=device)

        engine = EngineTestHelper(config=evapotranspiration_config)
        engine.setup(
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        )
        engine.run_till_terminate()
        actual_results = engine.get_output()
        expected_results, expected_precision = test_data["ModelResults"], test_data["Precision"]

        assert len(actual_results) == len(expected_results)

        # For layered and CO2 variants, we just verify they run without errors
        # (to achieve coverage) but don't check exact values since they use different
        # implementations that produce different results
        if variant in ("co2", "layered"):
            # Just verify we got results with the correct structure
            for model in actual_results:
                assert "day" in model
                for var in expected_precision.keys():
                    assert var in model
                    assert model[var].device.type == device, f"{var} should be on {device}"
        else:
            # For base variant, check exact values against reference
            for reference, model in zip(expected_results, actual_results, strict=False):
                assert reference["DAY"] == model["day"]
                for var in expected_precision.keys():
                    assert model[var].device.type == device, f"{var} should be on {device}"
                model_cpu = {
                    k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in model.items()
                }
                assert all(
                    abs(reference[var] - model_cpu[var]) < precision
                    for var, precision in expected_precision.items()
                )

    @pytest.mark.parametrize(
        "param",
        [
            "CFET",
            "DEPNR",
            "KDIFTB",
            "IAIRDU",
            "IOX",
            "CRAIRC",
            "SM0",
            "SMW",
            "SMFCF",
            "ET0",
        ],
    )
    def test_evapotranspiration_with_one_parameter_vector(self, param, device):
        test_data_url = f"{phy_data_folder}/test_transpiration_wofost72_05.yaml"
        test_data = get_test_data(test_data_url)
        crop_model_params = [
            "CFET",
            "DEPNR",
            "KDIFTB",
            "IAIRDU",
            "IOX",
            "CRAIRC",
            "SM0",
            "SMW",
            "SMFCF",
        ]
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = prepare_engine_input(
            test_data, crop_model_params, meteo_range_checks=False, device=device
        )

        if param == "ET0":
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
        elif param == "KDIFTB":
            repeated = crop_model_params_provider[param].repeat(10, 1)
            crop_model_params_provider.set_override(param, repeated, check=False)
        else:
            repeated = crop_model_params_provider[param].repeat(10)
            crop_model_params_provider.set_override(param, repeated, check=False)

        engine = EngineTestHelper(config=evapotranspiration_config)
        engine.setup(
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        )
        engine.run_till_terminate()
        actual_results = engine.get_output()
        expected_results, expected_precision = test_data["ModelResults"], test_data["Precision"]

        assert len(actual_results) == len(expected_results)
        for reference, model in zip(expected_results, actual_results, strict=False):
            assert reference["DAY"] == model["day"]
            for var in expected_precision.keys():
                assert model[var].device.type == device, f"{var} should be on {device}"
            model_cpu = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in model.items()}
            assert all(
                all(abs(reference[var] - model_cpu[var]) < precision)
                for var, precision in expected_precision.items()
            )

    @pytest.mark.parametrize(
        "param,delta",
        [
            ("CFET", 0.1),
            ("DEPNR", 1.0),
            ("KDIFTB", 0.05),
            ("SMW", 0.01),
            ("SMFCF", 0.01),
            ("SM0", 0.01),
        ],
    )
    def test_evapotranspiration_with_different_parameter_values(self, param, delta, device):
        test_data_url = f"{phy_data_folder}/test_transpiration_wofost72_05.yaml"
        test_data = get_test_data(test_data_url)
        crop_model_params = [
            "CFET",
            "DEPNR",
            "KDIFTB",
            "IAIRDU",
            "IOX",
            "CRAIRC",
            "SM0",
            "SMW",
            "SMFCF",
        ]
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = prepare_engine_input(
            test_data, crop_model_params, meteo_range_checks=False, device=device
        )

        test_value = crop_model_params_provider[param]
        if param == "KDIFTB":
            non_zeros_mask = test_value != 0
            param_vec = torch.stack([test_value + non_zeros_mask * delta, test_value])
        else:
            param_vec = torch.tensor(
                [test_value - delta, test_value + delta, test_value], device=device
            )
        crop_model_params_provider.set_override(param, param_vec, check=False)

        engine = EngineTestHelper(config=evapotranspiration_config)
        engine.setup(
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        )
        engine.run_till_terminate()
        actual_results = engine.get_output()
        expected_results, expected_precision = test_data["ModelResults"], test_data["Precision"]

        assert len(actual_results) == len(expected_results)
        for reference, model in zip(expected_results, actual_results, strict=False):
            assert reference["DAY"] == model["day"]
            for var in expected_precision.keys():
                assert model[var].device.type == device, f"{var} should be on {device}"
            model_cpu = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in model.items()}
            assert all(
                abs(reference[var] - model_cpu[var][-1]) < precision
                for var, precision in expected_precision.items()
            )

    def test_evapotranspiration_with_multiple_parameter_vectors(self, device):
        test_data_url = f"{phy_data_folder}/test_transpiration_wofost72_05.yaml"
        test_data = get_test_data(test_data_url)
        crop_model_params = [
            "CFET",
            "DEPNR",
            "KDIFTB",
            "IAIRDU",
            "IOX",
            "CRAIRC",
            "SM0",
            "SMW",
            "SMFCF",
        ]
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = prepare_engine_input(
            test_data, crop_model_params, meteo_range_checks=False, device=device
        )

        for param in crop_model_params:
            if param == "KDIFTB":
                repeated = crop_model_params_provider[param].repeat(10, 1)
            else:
                repeated = crop_model_params_provider[param].repeat(10)
            crop_model_params_provider.set_override(param, repeated, check=False)

        engine = EngineTestHelper(config=evapotranspiration_config)
        engine.setup(
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        )
        engine.run_till_terminate()
        actual_results = engine.get_output()
        expected_results, expected_precision = test_data["ModelResults"], test_data["Precision"]

        assert len(actual_results) == len(expected_results)
        for reference, model in zip(expected_results, actual_results, strict=False):
            assert reference["DAY"] == model["day"]
            assert all(
                all(abs(reference[var] - model[var]) < precision)
                for var, precision in expected_precision.items()
            )

    def test_evapotranspiration_with_multiple_parameter_arrays(self, device):
        test_data_url = f"{phy_data_folder}/test_transpiration_wofost72_05.yaml"
        test_data = get_test_data(test_data_url)
        crop_model_params = [
            "CFET",
            "DEPNR",
            "KDIFTB",
            "IAIRDU",
            "IOX",
            "CRAIRC",
            "SM0",
            "SMW",
            "SMFCF",
        ]
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = prepare_engine_input(
            test_data, crop_model_params, meteo_range_checks=False, device=device
        )

        # Use an arbitrary batched shape and keep weather vars consistent.
        batch_shape = (30, 5)
        for param in ("CFET", "DEPNR", "KDIFTB"):
            if param == "KDIFTB":
                repeated = crop_model_params_provider[param].repeat(*batch_shape, 1)
            else:
                repeated = crop_model_params_provider[param].broadcast_to(batch_shape)
            crop_model_params_provider.set_override(param, repeated, check=False)

        engine = EngineTestHelper(config=evapotranspiration_config)
        engine.setup(
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        )
        engine.run_till_terminate()
        actual_results = engine.get_output()
        expected_results, expected_precision = test_data["ModelResults"], test_data["Precision"]

        assert len(actual_results) == len(expected_results)
        for reference, model in zip(expected_results, actual_results, strict=False):
            assert reference["DAY"] == model["day"]
            assert all(
                torch.all(abs(reference[var] - model[var]) < precision)
                for var, precision in expected_precision.items()
            )
            assert all(model[var].shape == batch_shape for var in expected_precision.keys())

    def test_evapotranspiration_with_incompatible_parameter_vectors(self):
        test_data_url = f"{phy_data_folder}/test_transpiration_wofost72_05.yaml"
        test_data = get_test_data(test_data_url)
        crop_model_params = [
            "CFET",
            "DEPNR",
            "KDIFTB",
            "IAIRDU",
            "IOX",
            "CRAIRC",
            "SM0",
            "SMW",
            "SMFCF",
        ]
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = prepare_engine_input(test_data, crop_model_params, meteo_range_checks=False)

        crop_model_params_provider.set_override(
            "CFET", crop_model_params_provider["CFET"].repeat(10), check=False
        )
        crop_model_params_provider.set_override(
            "DEPNR", crop_model_params_provider["DEPNR"].repeat(5), check=False
        )

        engine = EngineTestHelper(config=evapotranspiration_config)
        with pytest.raises(ValueError, match="Non-matching shapes found in parameter provider!"):
            engine.setup(
                crop_model_params_provider,
                weather_data_provider,
                agro_management_inputs,
                external_states,
            )

    def test_evapotranspiration_with_incompatible_weather_parameter_vectors(self):
        test_data_url = f"{phy_data_folder}/test_transpiration_wofost72_05.yaml"
        test_data = get_test_data(test_data_url)
        crop_model_params = [
            "CFET",
            "DEPNR",
            "KDIFTB",
            "IAIRDU",
            "IOX",
            "CRAIRC",
            "SM0",
            "SMW",
            "SMFCF",
        ]
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = prepare_engine_input(test_data, crop_model_params, meteo_range_checks=False)

        crop_model_params_provider.set_override(
            "CFET", crop_model_params_provider["CFET"].repeat(10), check=False
        )

        # Broadcast weather variables to a shape that does not match the parameters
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

        engine = EngineTestHelper(config=evapotranspiration_config)
        with pytest.raises(ValueError):
            engine.setup(
                crop_model_params_provider,
                weather_data_provider,
                agro_management_inputs,
                external_states,
            )

    @pytest.mark.parametrize("test_data_url", wofost72_data_urls)
    def test_wofost_pp_with_evapotranspiration(self, test_data_url):
        test_data = get_test_data(test_data_url)
        crop_model_params = [
            "CFET",
            "DEPNR",
            "KDIFTB",
            "IAIRDU",
            "IOX",
            "CRAIRC",
            "SM0",
            "SMW",
            "SMFCF",
        ]
        (crop_model_params_provider, weather_data_provider, agro_management_inputs, _) = (
            prepare_engine_input(
                test_data,
                crop_model_params,
                return_weather_data_provider=True,
                meteo_range_checks=False,
            )
        )

        expected_results, expected_precision = test_data["ModelResults"], test_data["Precision"]

        with patch("pcse.crop.wofost72.Evapotranspiration", EvapotranspirationWrapper):
            model = Wofost72_PP(
                crop_model_params_provider, weather_data_provider, agro_management_inputs
            )
            model.run_till_terminate()
            actual_results = model.get_output()

            assert len(actual_results) == len(expected_results)
            for reference, model in zip(expected_results, actual_results, strict=False):
                assert reference["DAY"] == model["day"]
                for var, precision in expected_precision.items():
                    if abs(reference[var] - model[var]) >= precision:
                        print(
                            f"Mismatch for {var} on day {model['day']}: expected {reference[var]},"
                            + f" got {model[var]}, diff {abs(reference[var] - model[var])}"
                            + f", precision {precision}"
                        )
                assert all(
                    abs(reference[var] - model[var]) < precision
                    for var, precision in expected_precision.items()
                )


def _minimal_parvalues(
    device: str,
    *,
    include_co2: bool = False,
    include_layers: bool = False,
    include_omegac: bool = True,
):
    dtype = torch.float64
    pars: dict[str, object] = {
        "CFET": torch.tensor(1.0, dtype=dtype, device=device),
        "DEPNR": torch.tensor(2.0, dtype=dtype, device=device),
        "KDIFTB": torch.tensor([0.0, 0.69, 2.0, 0.69], dtype=dtype, device=device),
        "IAIRDU": torch.tensor(0.0, dtype=dtype, device=device),
        "IOX": torch.tensor(0.0, dtype=dtype, device=device),
        "CRAIRC": torch.tensor(0.06, dtype=dtype, device=device),
        "SM0": torch.tensor(0.40, dtype=dtype, device=device),
        "SMW": torch.tensor(0.15, dtype=dtype, device=device),
        "SMFCF": torch.tensor(0.29, dtype=dtype, device=device),
    }

    if include_co2:
        pars.update(
            {
                "CO2": torch.tensor(700.0, dtype=dtype, device=device),
                "CO2TRATB": torch.tensor([0.0, 1.0, 1000.0, 0.5], dtype=dtype, device=device),
            }
        )

    if include_layers:
        soil_profile = [
            SimpleNamespace(SMW=0.15, SMFCF=0.29, SM0=0.40, CRAIRC=0.06, Thickness=10.0),
            SimpleNamespace(SMW=0.16, SMFCF=0.30, SM0=0.41, CRAIRC=0.06, Thickness=20.0),
        ]
        pars["soil_profile"] = soil_profile
        if include_omegac:
            pars["OMEGAC"] = torch.tensor(1.0, dtype=dtype, device=device)

    return ParameterProvider(cropdata=pars)


@pytest.mark.usefixtures("fast_mode")
class TestEvapotranspirationVariants:
    def test_wrapper_selects_base(self, device):
        parvalues = _minimal_parvalues(device)
        kiosk = VariableKiosk()
        wrapper = EvapotranspirationWrapper(datetime.date(2000, 1, 1), kiosk, parvalues)
        assert isinstance(wrapper.etmodule, Evapotranspiration)

    def test_wrapper_selects_co2(self, device):
        parvalues = _minimal_parvalues(device, include_co2=True)
        kiosk = VariableKiosk()
        wrapper = EvapotranspirationWrapper(datetime.date(2000, 1, 1), kiosk, parvalues)
        assert isinstance(wrapper.etmodule, EvapotranspirationCO2)

    def test_wrapper_selects_layered(self, device):
        parvalues = _minimal_parvalues(device, include_co2=True, include_layers=True)
        kiosk = VariableKiosk()
        wrapper = EvapotranspirationWrapper(datetime.date(2000, 1, 1), kiosk, parvalues)
        assert isinstance(wrapper.etmodule, EvapotranspirationCO2Layered)

    def test_co2_reduces_tramx(self, device):
        def _kiosk_with_states():
            kiosk = VariableKiosk()
            oid = 0
            for name in ("DVS", "LAI", "SM"):
                kiosk.register_variable(oid, name, type="S", publish=True)
            kiosk.set_variable(oid, "DVS", torch.tensor(1.0, dtype=torch.float64, device=device))
            kiosk.set_variable(oid, "LAI", torch.tensor(3.0, dtype=torch.float64, device=device))
            kiosk.set_variable(oid, "SM", torch.tensor(0.25, dtype=torch.float64, device=device))
            return kiosk

        drv = dict(
            ET0=torch.tensor(0.5, dtype=torch.float64, device=device),
            E0=torch.tensor(0.6, dtype=torch.float64, device=device),
            ES0=torch.tensor(0.55, dtype=torch.float64, device=device),
            CO2=torch.tensor(700.0, dtype=torch.float64, device=device),
        )

        p_base = _minimal_parvalues(device)
        kiosk_base = _kiosk_with_states()
        base = Evapotranspiration(datetime.date(2000, 1, 1), kiosk_base, p_base)
        base.calc_rates(datetime.date(2000, 1, 2), drv)
        tramx_base = base.rates.TRAMX

        p_co2 = _minimal_parvalues(device, include_co2=True)
        kiosk_co2 = _kiosk_with_states()
        co2 = EvapotranspirationCO2(datetime.date(2000, 1, 1), kiosk_co2, p_co2)
        co2.calc_rates(datetime.date(2000, 1, 2), drv)
        tramx_co2 = co2.rates.TRAMX

        assert torch.all(tramx_co2 <= tramx_base)

    def _layered_module(self, device):
        """Layered module with two saturated layers and oxygen stress enabled."""
        dtype = torch.float64
        pars = _minimal_parvalues(device, include_co2=True, include_layers=True)
        pars.set_override("IOX", torch.tensor(1.0, dtype=dtype, device=device), check=False)

        kiosk = VariableKiosk()
        oid = 0
        for name in ("DVS", "LAI", "RD", "SM", "DSOS"):
            kiosk.register_variable(oid, name, type="S", publish=True)
        kiosk.set_variable(oid, "DVS", torch.tensor(1.0, dtype=dtype, device=device))
        kiosk.set_variable(oid, "LAI", torch.tensor(3.0, dtype=dtype, device=device))
        kiosk.set_variable(oid, "RD", torch.tensor(40.0, dtype=dtype, device=device))
        kiosk.set_variable(oid, "DSOS", torch.tensor(0.0, dtype=dtype, device=device))
        # Both layers saturated: SM > SM0 - CRAIRC (0.34 and 0.35)
        kiosk.set_variable(
            oid,
            "SM",
            [torch.tensor(0.39, dtype=dtype, device=device)] * 2,
        )

        drv = dict(
            ET0=torch.tensor(0.5, dtype=dtype, device=device),
            E0=torch.tensor(0.6, dtype=dtype, device=device),
            ES0=torch.tensor(0.55, dtype=dtype, device=device),
        )
        module = EvapotranspirationCO2Layered(datetime.date(2000, 1, 1), kiosk, pars)
        return module, drv, kiosk

    def test_layered_oxygen_stress_follows_the_water_balance_counter(self, device):
        """Layered oxygen stress reads DSOS from the water balance.

        PCSE 6.1 does not count saturated layers inside evapotranspiration. With
        the counter at zero the reduction stays at one; after four days it equals
        the layer-specific maximum.
        """
        module, drv, kiosk = self._layered_module(device)
        dtype = torch.float64

        module.calc_rates(datetime.date(2000, 1, 2), drv)
        assert torch.allclose(module.rates.RFOS, torch.ones_like(module.rates.RFOS))

        kiosk.set_variable(0, "DSOS", torch.tensor(4.0, dtype=dtype, device=device))
        module.calc_rates(datetime.date(2000, 1, 3), drv)
        rfosmx = [(0.40 - 0.39) / 0.06, (0.41 - 0.39) / 0.06]
        assert module.rates.RFOS.tolist() == pytest.approx(rfosmx)

    def test_missing_omegac_defaults_to_one(self, device):
        """A wheat file without OMEGAC still builds, with no extra compensation.

        The default stays on the module. A later crop value on the same
        provider is what the next module reads.
        """
        dtype = torch.float64
        pars = _minimal_parvalues(
            device, include_co2=True, include_layers=True, include_omegac=False
        )
        module = EvapotranspirationCO2Layered(datetime.date(2000, 1, 1), VariableKiosk(), pars)
        assert torch.allclose(module.params.OMEGAC, torch.tensor(1.0, dtype=dtype, device=device))
        assert "OMEGAC" not in pars

        pars._cropdata["OMEGAC"] = torch.tensor(0.6, dtype=dtype, device=device)
        later = EvapotranspirationCO2Layered(datetime.date(2000, 1, 1), VariableKiosk(), pars)
        assert torch.allclose(later.params.OMEGAC, torch.tensor(0.6, dtype=dtype, device=device))

    def test_layer_below_wilting_point_does_not_transpire(self, device):
        """Uptake from a dry layer is zero rather than its negative availability."""
        dtype = torch.float64
        pars = _minimal_parvalues(device, include_co2=True, include_layers=True)
        kiosk = VariableKiosk()
        oid = 0
        for name in ("DVS", "LAI", "RD", "SM"):
            kiosk.register_variable(oid, name, type="S", publish=True)
        kiosk.set_variable(oid, "DVS", torch.tensor(1.0, dtype=dtype, device=device))
        kiosk.set_variable(oid, "LAI", torch.tensor(3.0, dtype=dtype, device=device))
        kiosk.set_variable(oid, "RD", torch.tensor(30.0, dtype=dtype, device=device))
        kiosk.set_variable(
            oid,
            "SM",
            [
                torch.tensor(0.05, dtype=dtype, device=device),
                torch.tensor(0.30, dtype=dtype, device=device),
            ],
        )
        drv = dict(
            ET0=torch.tensor(0.5, dtype=dtype, device=device),
            E0=torch.tensor(0.6, dtype=dtype, device=device),
            ES0=torch.tensor(0.55, dtype=dtype, device=device),
        )
        module = EvapotranspirationCO2Layered(datetime.date(2000, 1, 1), kiosk, pars)
        module.calc_rates(datetime.date(2000, 1, 2), drv)
        assert torch.all(module.rates.TRALY >= 0)
        assert torch.all(module.rates.TRA > 0)
        assert torch.allclose(module.rates.TRALY[0], torch.zeros_like(module.rates.TRALY[0]))

    def test_layered_kernel_compiles_and_matches_eager(self, inductor_compiler):
        """`_layered_rates` must compile with fullgraph=True and give eager results.

        The kernel switches the oxygen-stress branch on parameters and validates the
        layer count; a Python `if` on a tensor value or a `raise` inside the kernel
        breaks the graph, which is what this test guards against. Skipped where
        inductor has no C++ compiler to build the generated kernel.
        """
        module, drv, _kiosk = self._layered_module("cpu")
        module.calc_rates(datetime.date(2000, 1, 2), drv)
        eager_tra = module.rates.TRA.clone()
        eager_rfos = module.rates.RFOS.clone()

        ComputeConfig.set_compile(True)
        try:
            compiled_module, compiled_drv, _kiosk = self._layered_module("cpu")
            compiled_module.calc_rates(datetime.date(2000, 1, 2), compiled_drv)
        finally:
            ComputeConfig.reset_to_defaults()

        torch.testing.assert_close(compiled_module.rates.TRA, eager_tra)
        torch.testing.assert_close(compiled_module.rates.RFOS, eager_rfos)


@pytest.mark.usefixtures("fast_mode")
class TestDiffEvapotranspirationGradients:
    param_names = ["CFET", "DEPNR", "KDIFTB", "SMW", "SMFCF", "SM0", "CRAIRC"]
    output_names = ["EVWMX", "EVSMX", "TRAMX", "TRA", "RFTRA"]

    param_configs = {
        "single": {
            "CFET": (1.0, torch.float64),
            "DEPNR": (2.0, torch.float64),
            "KDIFTB": ([[0.0, 0.69, 2.0, 0.69]], torch.float64),
            "SMW": (0.15, torch.float64),
            "SMFCF": (0.29, torch.float64),
            "SM0": (0.40, torch.float64),
            "CRAIRC": (0.06, torch.float64),
        },
        "tensor": {
            "CFET": ([0.8, 1.0, 1.2], torch.float64),
            "DEPNR": ([1.0, 2.0, 4.0], torch.float64),
            "KDIFTB": (
                [[0.0, 0.60, 2.0, 0.60], [0.0, 0.69, 2.0, 0.69], [0.0, 0.78, 2.0, 0.78]],
                torch.float64,
            ),
            "SMW": ([0.12, 0.15, 0.18], torch.float64),
            "SMFCF": ([0.26, 0.29, 0.32], torch.float64),
            "SM0": ([0.37, 0.40, 0.43], torch.float64),
            "CRAIRC": ([0.04, 0.06, 0.08], torch.float64),
        },
    }

    gradient_mapping = {
        "CFET": ["TRAMX", "TRA", "RFTRA"],
        "DEPNR": ["TRA", "RFTRA"],
        "KDIFTB": ["EVWMX", "EVSMX", "TRAMX", "TRA"],
        "SMW": ["TRA", "RFTRA"],
        "SMFCF": ["TRA", "RFTRA"],
        "SM0": ["TRA", "RFTRA"],
        "CRAIRC": ["TRA", "RFTRA"],
    }

    gradient_params = []
    no_gradient_params = []
    for param_name in param_names:
        for output_name in output_names:
            if output_name in gradient_mapping.get(param_name, []):
                gradient_params.append((param_name, output_name))
            else:
                no_gradient_params.append((param_name, output_name))

    @pytest.mark.parametrize("param_name,output_name", no_gradient_params)
    @pytest.mark.parametrize("config_type", ["single", "tensor"])
    def test_no_gradients(self, param_name, output_name, config_type, device):
        model = get_test_diff_evapotranspiration_model(device=device)
        value, dtype = self.param_configs[config_type][param_name]
        param = torch.nn.Parameter(torch.tensor(value, dtype=dtype, device=device))
        output = model({param_name: param})
        loss = output[output_name].sum()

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
        model = get_test_diff_evapotranspiration_model(device=device)
        value, dtype = self.param_configs[config_type][param_name]
        param = torch.nn.Parameter(torch.tensor(value, dtype=dtype, device=device))

        output = model({param_name: param})
        loss = output[output_name].sum()

        grads = torch.autograd.grad(loss, param, retain_graph=True)[0]
        assert grads is not None, f"Gradients for {param_name} should not be None"

        param.grad = None
        loss.backward()
        grad_backward = param.grad

        assert grad_backward is not None, f"Backward gradients for {param_name} should not be None"
        assert torch.all(grad_backward == grads), "Forward and backward gradients should match"

    @pytest.mark.parametrize("param_name,output_name", gradient_params)
    @pytest.mark.parametrize("config_type", ["single", "tensor"])
    def test_gradients_numerical(self, param_name, output_name, config_type, device):
        value, _ = self.param_configs[config_type][param_name]
        param = torch.nn.Parameter(torch.tensor(value, dtype=torch.float64, device=device))

        numerical_grad = calculate_numerical_grad(
            lambda: get_test_diff_evapotranspiration_model(device=device),
            param_name,
            param,
            output_name,
        )

        model = get_test_diff_evapotranspiration_model(device=device)
        output = model({param_name: param})
        loss = output[output_name].sum()
        grads = torch.autograd.grad(loss, param, retain_graph=True)[0]

        torch.testing.assert_close(
            numerical_grad.detach().cpu(),
            grads.detach().cpu(),
            rtol=1e-3,
            atol=1e-3,
        )

        if torch.all(grads == 0):
            warnings.warn(
                f"Gradient for parameter '{param_name}'"
                + f" w.r.t '{output_name}' is zero: {grads.data}",
                UserWarning,
            )


def test_co2_evapotranspiration_matches_pcse():
    """CO2-adjusted transpiration follows PCSE when the canopy has emerged."""
    from pcse.base.parameter_providers import ParameterProvider
    from pcse.base.variablekiosk import VariableKiosk
    from pcse.crop.wofost.evapotranspiration import EvapotranspirationCO2 as PcseCO2
    from diffwofost.physical_models.config import ComputeConfig

    ComputeConfig.set_dtype(torch.float64)
    ComputeConfig.set_device("cpu")
    day = datetime.date(2010, 6, 1)
    crop = {
        "CFET": 1.0,
        "DEPNR": 4.5,
        "KDIFTB": [0.0, 0.6, 2.0, 0.6],
        "IAIRDU": 0.0,
        "IOX": 0.0,
        "CO2": 360.0,
        "CO2TRATB": [40.0, 1.0, 1000.0, 0.8],
    }
    soil = {"CRAIRC": 0.06, "SM0": 0.45, "SMW": 0.10, "SMFCF": 0.30}
    states = {"DVS": 1.0, "LAI": 3.0, "SM": 0.18}
    weather = {"ET0": 0.4, "E0": 0.5, "ES0": 0.35}

    def kiosk_of(values):
        kiosk = VariableKiosk()
        for name, value in values.items():
            kiosk.register_variable(0, name, type="S", publish=True)
            kiosk.set_variable(0, name, value)
        return kiosk

    pcse = PcseCO2(day, kiosk_of(states), ParameterProvider(cropdata=crop, soildata=soil))
    pcse(day, SimpleNamespace(**weather))
    diff = EvapotranspirationCO2(
        day,
        kiosk_of({name: torch.tensor(value) for name, value in states.items()}),
        ParameterProvider(cropdata=crop, soildata=soil),
    )
    diff.calc_rates(day, weather)
    for name in ("TRAMX", "TRA", "EVSMX", "RFTRA"):
        actual = getattr(diff.rates, name)
        expected = torch.tensor(getattr(pcse.rates, name), dtype=actual.dtype)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8)


def test_co2_gradient_matches_numerical():
    """CO2 changes maximum transpiration through CO2TRATB."""
    from pcse.base.parameter_providers import ParameterProvider
    from pcse.base.variablekiosk import VariableKiosk
    from diffwofost.physical_models.config import ComputeConfig

    ComputeConfig.set_dtype(torch.float64)
    ComputeConfig.set_device("cpu")
    day = datetime.date(2010, 6, 1)
    crop = {
        "CFET": 1.0,
        "DEPNR": 4.5,
        "KDIFTB": [0.0, 0.6, 2.0, 0.6],
        "IAIRDU": 0.0,
        "IOX": 0.0,
        "CO2": 360.0,
        "CO2TRATB": [40.0, 1.0, 1000.0, 0.8],
    }
    soil = {"CRAIRC": 0.06, "SM0": 0.45, "SMW": 0.10, "SMFCF": 0.30}
    states = {"DVS": 1.0, "LAI": 3.0, "SM": 0.18}
    weather = {"ET0": 0.4, "E0": 0.5, "ES0": 0.35}

    def tramx(co2):
        provider = ParameterProvider(cropdata=crop, soildata=soil)
        provider.set_override("CO2", co2, check=False)
        kiosk = VariableKiosk()
        for name, value in states.items():
            kiosk.register_variable(0, name, type="S", publish=True)
            kiosk.set_variable(0, name, torch.tensor(value, dtype=torch.float64))
        model = EvapotranspirationCO2(day, kiosk, provider)
        model.calc_rates(day, weather)
        return model.rates.TRAMX

    param = torch.nn.Parameter(torch.tensor(360.0, dtype=torch.float64))
    loss = tramx(param).sum()
    autograd = torch.autograd.grad(loss, param)[0]
    delta = 1e-4
    with torch.no_grad():
        numerical = (tramx(param.detach() + delta) - tramx(param.detach() - delta)).sum()
        numerical = numerical / (2 * delta)
    assert torch.isfinite(autograd).all()
    assert autograd.item() != 0
    torch.testing.assert_close(autograd, numerical, rtol=1e-3, atol=1e-3)


def test_omegac_gradient_matches_numerical():
    """OMEGAC caps compensation, so actual transpiration depends on it."""
    ComputeConfig.set_dtype(torch.float64)
    ComputeConfig.set_device("cpu")
    day = datetime.date(2010, 6, 1)
    dtype = torch.float64
    soil_profile = [
        SimpleNamespace(SMW=0.10, SMFCF=0.35, SM0=0.45, CRAIRC=0.06, Thickness=50.0),
        SimpleNamespace(SMW=0.10, SMFCF=0.35, SM0=0.45, CRAIRC=0.06, Thickness=50.0),
    ]
    crop = {
        "CFET": torch.tensor(1.0, dtype=dtype),
        "DEPNR": torch.tensor(4.5, dtype=dtype),
        "KDIFTB": torch.tensor([0.0, 0.6, 2.0, 0.6], dtype=dtype),
        "IAIRDU": torch.tensor(0.0, dtype=dtype),
        "IOX": torch.tensor(0.0, dtype=dtype),
        "CO2": torch.tensor(360.0, dtype=dtype),
        "CO2TRATB": torch.tensor([40.0, 1.0, 1000.0, 1.0], dtype=dtype),
        "soil_profile": soil_profile,
    }
    states = {
        "DVS": torch.tensor(1.0, dtype=dtype),
        "LAI": torch.tensor(3.0, dtype=dtype),
        "RD": torch.tensor(40.0, dtype=dtype),
        "SM": [torch.tensor(0.16, dtype=dtype), torch.tensor(0.16, dtype=dtype)],
        "DSOS": torch.tensor(0.0, dtype=dtype),
    }
    weather = {"ET0": 0.5, "E0": 0.6, "ES0": 0.45}

    def transpiration(omegac):
        provider = ParameterProvider(cropdata={**crop, "OMEGAC": omegac})
        kiosk = VariableKiosk()
        for name, value in states.items():
            kiosk.register_variable(0, name, type="S", publish=True)
            kiosk.set_variable(0, name, value)
        model = EvapotranspirationCO2Layered(day, kiosk, provider)
        model.calc_rates(day, weather)
        return model.rates.TRA

    param = torch.nn.Parameter(torch.tensor(0.85, dtype=dtype))
    loss = transpiration(param).sum()
    autograd = torch.autograd.grad(loss, param)[0]
    delta = 1e-4
    with torch.no_grad():
        high = transpiration(param.detach() + delta)
        low = transpiration(param.detach() - delta)
        numerical = (high - low).sum() / (2 * delta)
    assert torch.isfinite(autograd).all()
    assert autograd.item() != 0
    torch.testing.assert_close(autograd, numerical, rtol=1e-3, atol=1e-4)
