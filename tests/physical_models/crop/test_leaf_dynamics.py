import datetime
import warnings
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
from pcse.base.parameter_providers import ParameterProvider
from pcse.base.variablekiosk import VariableKiosk
from pcse.crop.leaf_dynamics import WOFOST_Leaf_Dynamics_N as PcseLeafDynamicsN
from pcse.models import Wofost72_PP
from diffwofost.physical_models.config import Configuration
from diffwofost.physical_models.crop.leaf_dynamics import WOFOST_Leaf_Dynamics
from diffwofost.physical_models.crop.leaf_dynamics import WOFOST_Leaf_Dynamics_N
from diffwofost.physical_models.test import EngineTestHelper
from diffwofost.physical_models.test import calculate_numerical_grad
from diffwofost.physical_models.test import get_test_data
from diffwofost.physical_models.test import prepare_engine_input
from .. import phy_data_folder

leaf_dynamics_config = Configuration(
    CROP=WOFOST_Leaf_Dynamics,
    OUTPUT_VARS=["LAI", "TWLV"],
)


def get_test_diff_leaf_model():
    test_data_url = f"{phy_data_folder}/test_leafdynamics_wofost72_05.yaml"
    test_data = get_test_data(test_data_url)
    crop_model_params = ["SPAN", "TDWI", "TBASE", "PERDL", "RGRLAI"]
    (crop_model_params_provider, weather_data_provider, agro_management_inputs, external_states) = (
        prepare_engine_input(test_data, crop_model_params)
    )
    return DiffLeafDynamics(
        crop_model_params_provider,
        weather_data_provider,
        agro_management_inputs,
        leaf_dynamics_config,
        external_states,
    )


class DiffLeafDynamics(torch.nn.Module):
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

        return {var: torch.stack([item[var] for item in results]) for var in ["LAI", "TWLV"]}


@pytest.mark.usefixtures("fast_mode")
class TestLeafDynamics:
    leafdynamics_data_urls = [
        f"{phy_data_folder}/test_leafdynamics_wofost72_{i:02d}.yaml"
        for i in range(1, 45)  # there are 44 test files
    ]

    wofost72_data_urls = [
        f"{phy_data_folder}/test_potentialproduction_wofost72_{i:02d}.yaml"
        for i in range(1, 45)  # there are 44 test files
    ]

    @pytest.mark.parametrize("test_data_url", leafdynamics_data_urls)
    def test_leaf_dynamics_with_testengine(self, test_data_url, device):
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

        engine = EngineTestHelper(config=leaf_dynamics_config)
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
    def test_leaf_dynamics_with_one_parameter_vector(self, param, device):
        # prepare model input
        test_data_url = f"{phy_data_folder}/test_leafdynamics_wofost72_05.yaml"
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
            # Broadcast weather variables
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

        engine = EngineTestHelper(config=leaf_dynamics_config)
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
    def test_leaf_dynamics_with_different_parameter_values(self, param, delta, device):
        # prepare model input
        test_data_url = f"{phy_data_folder}/test_leafdynamics_wofost72_05.yaml"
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
            param_vec = torch.tensor([test_value - delta, test_value + delta, test_value])
        crop_model_params_provider.set_override(param, param_vec, check=False)

        engine = EngineTestHelper(config=leaf_dynamics_config)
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

    def test_leaf_dynamics_with_multiple_parameter_vectors(self, device):
        # prepare model input
        test_data_url = f"{phy_data_folder}/test_leafdynamics_wofost72_05.yaml"
        test_data = get_test_data(test_data_url)
        crop_model_params = ["SPAN", "TDWI", "TBASE", "PERDL", "RGRLAI", "KDIFTB", "SLATB"]
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = prepare_engine_input(test_data, crop_model_params)

        # Setting a vector (with one value) for the TDWI and SPAN parameters
        for param in ("TDWI", "SPAN", "RGRLAI", "TBASE", "PERDL", "KDIFTB", "SLATB"):
            if param in ("KDIFTB", "SLATB"):
                # AfgenTrait parameters need to have shape (N, M)
                repeated = crop_model_params_provider[param].repeat(10, 1)
            else:
                repeated = crop_model_params_provider[param].repeat(10)
            crop_model_params_provider.set_override(param, repeated, check=False)

        engine = EngineTestHelper(config=leaf_dynamics_config)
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

    def test_leaf_dynamics_with_multiple_parameter_arrays(self, device):
        # prepare model input
        test_data_url = f"{phy_data_folder}/test_leafdynamics_wofost72_05.yaml"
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

        engine = EngineTestHelper(config=leaf_dynamics_config)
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

    def test_leaf_dynamics_with_incompatible_parameter_vectors(self):
        # prepare model input
        test_data_url = f"{phy_data_folder}/test_leafdynamics_wofost72_05.yaml"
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

        engine = EngineTestHelper(config=leaf_dynamics_config)
        with pytest.raises(ValueError):
            engine.setup(
                crop_model_params_provider,
                weather_data_provider,
                agro_management_inputs,
                external_states,
            )

    def test_leaf_dynamics_with_incompatible_weather_parameter_vectors(self):
        # prepare model input
        test_data_url = f"{phy_data_folder}/test_leafdynamics_wofost72_05.yaml"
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

        engine = EngineTestHelper(config=leaf_dynamics_config)
        with pytest.raises(ValueError):
            engine.setup(
                crop_model_params_provider,
                weather_data_provider,
                agro_management_inputs,
                external_states,
            )

    @pytest.mark.parametrize("test_data_url", wofost72_data_urls)
    def test_wofost_pp_with_leaf_dynamics(self, test_data_url):
        # prepare model input
        test_data = get_test_data(test_data_url)
        crop_model_params = ["SPAN", "TDWI", "TBASE", "PERDL", "RGRLAI", "KDIFTB", "SLATB"]
        (crop_model_params_provider, weather_data_provider, agro_management_inputs, _) = (
            prepare_engine_input(test_data, crop_model_params, return_weather_data_provider=True)
        )

        # get expected results from YAML test data
        expected_results, expected_precision = test_data["ModelResults"], test_data["Precision"]

        with patch("pcse.crop.wofost72.Leaf_Dynamics", WOFOST_Leaf_Dynamics):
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

    @pytest.mark.parametrize("test_data_url", leafdynamics_data_urls)
    def test_leaf_dynamics_with_sigmoid_approx(self, test_data_url):
        """Test if sigmoid approximation gives same results as leaf dynamics.

        This should be the case since WOFOST_Leaf_Dynamics uses STE method.
        In practice, no approximation is done when not insterested in gradients.
        """
        # prepare model input
        test_data = get_test_data(test_data_url)
        crop_model_params = ["SPAN", "TDWI", "TBASE", "PERDL", "RGRLAI", "KDIFTB", "SLATB"]
        (
            crop_model_params_provider,
            weather_data_provider,
            agro_management_inputs,
            external_states,
        ) = prepare_engine_input(test_data, crop_model_params)

        # Make SPAN a parameter requiring gradients
        crop_model_params_provider["SPAN"].requires_grad = True

        engine = EngineTestHelper(config=leaf_dynamics_config)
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
                abs(reference[var] - model[var]) < precision
                for var, precision in expected_precision.items()
            )


class _ShortLeafDynamics(WOFOST_Leaf_Dynamics):
    INITIAL_LEAF_CLASSES = 4


def test_leaf_dynamics_extends_leaf_classes(device):
    # Starting from very short leaf-class arrays, which are extended several times during
    # the run, must give the same results and gradients as the default arrays.
    def run(component):
        model = get_test_diff_leaf_model()
        model.engine = EngineTestHelper(
            config=Configuration(CROP=component, OUTPUT_VARS=["LAI", "TWLV"])
        )
        span = torch.nn.Parameter(model.crop_model_params_provider["SPAN"].clone())
        tdwi = torch.nn.Parameter(model.crop_model_params_provider["TDWI"].clone())
        output = model({"SPAN": span, "TDWI": tdwi})
        grads = torch.autograd.grad(output["LAI"].sum() + output["TWLV"].sum(), [span, tdwi])
        return output, grads, model.engine.crop.states.LVCUM.shape[0]

    expected, expected_grads, default_size = run(WOFOST_Leaf_Dynamics)
    actual, actual_grads, size = run(_ShortLeafDynamics)

    n_days = len(actual["LAI"])
    assert default_size == WOFOST_Leaf_Dynamics.INITIAL_LEAF_CLASSES
    n_doublings = (size // _ShortLeafDynamics.INITIAL_LEAF_CLASSES).bit_length() - 1
    assert size == _ShortLeafDynamics.INITIAL_LEAF_CLASSES * 2**n_doublings  # only doubled
    assert n_doublings > 1 and size // 2 < n_days <= size  # extended several times, as needed
    for var in ("LAI", "TWLV"):
        torch.testing.assert_close(actual[var], expected[var], rtol=0, atol=0)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        assert torch.all(torch.isfinite(actual_grad))
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


@pytest.mark.usefixtures("fast_mode")
class TestDiffLeafDynamicsGradients:
    """Parametrized tests for gradient calculations in leaf dynamics."""

    # Define parameters and outputs
    param_names = ["TDWI", "SPAN", "RGRLAI", "TBASE", "PERDL", "KDIFTB", "SLATB"]
    output_names = ["LAI", "TWLV"]

    # Define parameter configurations (value, dtype)
    param_configs = {
        "single": {
            "TDWI": (0.2, torch.float64),
            "SPAN": (30, torch.float64),
            "RGRLAI": (0.016, torch.float64),
            "TBASE": (3.0, torch.float64),
            "PERDL": (0.03, torch.float64),
            "KDIFTB": ([[0.0, 0.6, 2.0, 0.6]], torch.float64),
            "SLATB": ([[0.0, 0.002, 2.0, 0.002]], torch.float64),
        },
        "tensor": {
            "TDWI": ([0.1, 0.2, 0.3], torch.float64),
            "SPAN": ([25, 30, 35], torch.float64),
            "RGRLAI": ([-10, 0.08, 1], torch.float64),
            "TBASE": ([-3.0, 0.0, 3.0], torch.float64),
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
        },
    }

    # Define which parameter-output pairs should have gradients
    # Format: {param_name: [list of outputs that should have gradients]}
    gradient_mapping = {
        "TDWI": ["LAI", "TWLV"],
        "SPAN": ["LAI"],
        "RGRLAI": ["LAI"],
        "TBASE": ["LAI"],
        "PERDL": ["TWLV"],
        "KDIFTB": ["LAI"],
        "SLATB": ["LAI"],
    }

    # Generate all combinations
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
        """Test cases where parameters should not have gradients for specific outputs."""
        model = get_test_diff_leaf_model()
        value, dtype = self.param_configs[config_type][param_name]
        param = torch.nn.Parameter(torch.tensor(value, dtype=dtype, device=device))
        output = model({param_name: param})
        loss = output[output_name].sum()

        grads = torch.autograd.grad(loss, param, retain_graph=True, allow_unused=True)[0]
        if grads is not None:
            assert torch.all((grads == 0) | torch.isnan(grads)), (
                f"Gradient for {param_name} w.r.t. {output_name} should be zero or NaN"
            )

    @pytest.mark.parametrize("param_name,output_name", gradient_params)
    @pytest.mark.parametrize("config_type", ["single", "tensor"])
    def test_gradients_forward_backward_match(self, param_name, output_name, config_type, device):
        """Test that forward and backward gradients match for parameter-output pairs."""
        model = get_test_diff_leaf_model()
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
            lambda: get_test_diff_leaf_model(), param_name, param, output_name
        )

        model = get_test_diff_leaf_model()
        output = model({param_name: param})
        loss = output[output_name].sum()

        # this is ∂loss/∂param, for comparison with numerical gradient
        grads = torch.autograd.grad(loss, param, retain_graph=True)[0]

        # for span, the numerical gradient can't be equal to the pytorch one
        # because we are using STE method
        if (param_name, output_name) not in {("SPAN", "LAI")}:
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


def _close(actual, expected):
    expected_tensor = torch.tensor(expected, dtype=actual.dtype, device=actual.device)
    assert torch.isclose(actual, expected_tensor, rtol=1e-7, atol=1e-9)


def _kiosk(values):
    kiosk = VariableKiosk()
    for name, value in values.items():
        kiosk.register_variable(0, name, type="S", publish=True)
        kiosk.set_variable(0, name, value)
    return kiosk


def _leaf_parameters(span):
    return ParameterProvider(
        cropdata={
            "RGRLAI": 0.02,
            "SPAN": span,
            "TBASE": 0.0,
            "PERDL": 0.03,
            "TDWI": 100.0,
            "SLATB": [0.0, 0.002, 2.0, 0.002],
            "KDIFTB": [0.0, 0.6, 2.0, 0.6],
        }
    )


def _leaf_states(dvs, nsllv, rfrgrl, realloc_lv, rftra):
    return {
        "DVS": dvs,
        "FL": 0.6,
        "FR": 0.2,
        "SAI": 0.0,
        "PAI": 0.0,
        "ADMI": 20.0,
        "RFTRA": rftra,
        "NSLLV": nsllv,
        "RFRGRL": rfrgrl,
        "REALLOC_LV": realloc_lv,
    }


def _leaf_pair(dvs, nsllv, rfrgrl, span, realloc_lv=0.0, rftra=1.0):
    day = datetime.date(2010, 6, 1)
    states = _leaf_states(dvs, nsllv, rfrgrl, realloc_lv, rftra)
    parameters = _leaf_parameters(span)
    pcse = PcseLeafDynamicsN(day, _kiosk(states), parameters)
    tensor_states = {name: torch.tensor(value) for name, value in states.items()}
    diff = WOFOST_Leaf_Dynamics_N(day, _kiosk(tensor_states), parameters)
    weather = {"TEMP": 15.0}
    pcse.calc_rates(day, SimpleNamespace(**weather))
    diff.calc_rates(day, {name: torch.tensor(value) for name, value in weather.items()})
    return day, pcse, diff


def test_nitrogen_stress_scales_age_driven_leaf_death():
    """Age-driven leaf death follows PCSE when NSLLV is above and below one."""
    for nsllv in (0.5, 1.5):
        _day, pcse, diff = _leaf_pair(dvs=1.0, nsllv=nsllv, rfrgrl=1.0, span=-1.0)
        _close(diff.rates.DALV, pcse.rates.DALV)
        _close(diff.rates.DRLV, pcse.rates.DRLV)


def test_juvenile_expansion_follows_water_and_nitrogen_stress():
    """Sink-limited leaf expansion follows PCSE while the canopy is still juvenile."""
    _day, pcse, diff = _leaf_pair(dvs=0.1, nsllv=1.0, rfrgrl=0.5, span=40.0, rftra=0.4)
    _close(diff.rates.GLAIEX, pcse.rates.GLAIEX)


def test_leaf_reallocation_scales_living_biomass():
    """Reallocation removes the same fraction of living leaf biomass as PCSE."""
    day, pcse, diff = _leaf_pair(dvs=1.5, nsllv=1.0, rfrgrl=1.0, span=40.0, realloc_lv=10.0)
    next_day = day + datetime.timedelta(days=1)
    pcse.integrate(next_day)
    diff.integrate(next_day)
    _close(diff.states.WLV, pcse.states.WLV)
