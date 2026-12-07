import numpy as np
import pytest
import torch
from traitlets_pcse import HasTraits
from traitlets_pcse import TraitError
from diffwofost.physical_models.config import ComputeConfig
from diffwofost.physical_models.traitlets import EnumTensor


class Container(HasTraits):
    START = EnumTensor(["sowing", "emergence"])


class TestEnumTensor:
    def test_plain_string(self):
        c = Container(START="emergence")
        assert c.START.shape == ()
        assert c.START == 1

    def test_list_of_strings(self):
        c = Container(START=["sowing", "emergence", "emergence"])
        torch.testing.assert_close(c.START, torch.tensor([0.0, 1.0, 1.0]), check_dtype=False)

    def test_array_of_strings(self):
        c = Container(START=np.array([["emergence", "sowing"], ["sowing", "sowing"]]))
        expected = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        torch.testing.assert_close(c.START, expected, check_dtype=False)

    def test_object_array_of_strings(self):
        c = Container(START=np.array(["emergence", "sowing"], dtype=object))
        torch.testing.assert_close(c.START, torch.tensor([1.0, 0.0]), check_dtype=False)

    def test_tensor_passes_unchanged(self):
        value = torch.tensor([1.0, 0.0], dtype=ComputeConfig.get_dtype())
        c = Container(START=value)
        assert c.START is value

    @pytest.mark.parametrize(
        "value", ["planting", ["sowing", "planting"], np.array(["sowing", None], dtype=object)]
    )
    def test_unknown_string_raises(self, value):
        with pytest.raises(TraitError):
            Container(START=value)
