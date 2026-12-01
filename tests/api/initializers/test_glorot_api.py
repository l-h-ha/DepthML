from unittest.mock import patch

import numpy as np

from depthtensor import float32, float64
from depthml.initializers.glorot import GlorotNormal, GlorotUniform

def test_glorot_uniform_samples_with_device_and_dtype():
    initializer = GlorotUniform()
    shape = (100, 200)
    limit = np.sqrt(6.0 / sum(shape))

    with patch("depthml.initializers.glorot.uniform") as uniform:
        result = initializer(shape, device="cpu", requires_grad=True, dtype=float32)

    uniform.assert_called_once_with(
        low=-limit, high=limit, size=shape, device="cpu", requires_grad=True, dtype=float32
    )
    assert result is uniform.return_value

def test_glorot_normal_scales_samples_in_place():
    initializer = GlorotNormal()
    shape = (100, 200)
    expected_std = np.sqrt(2.0 / sum(shape), dtype=float64)

    with patch("depthml.initializers.glorot.randn") as randn:
        sample = randn.return_value
        data = sample.data
        result = initializer(shape, device="cuda", requires_grad=True, dtype=float64)

    randn.assert_called_once_with(*shape, device="cuda", requires_grad=True, dtype=float64)
    data.__imul__.assert_called_once_with(expected_std)
    assert result is sample
