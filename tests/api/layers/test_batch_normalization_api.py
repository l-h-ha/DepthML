import pytest
from depthml.layers.batch_normalization import BatchNormalization

def test_batch_norm_build():
    layer = BatchNormalization(axis=1)  # Normalizing across the Channel axis
    # input_shape format is (C, H, W). E.g., (32, 64, 64)
    layer.build(input_shape=(32, 64, 64), device="cpu")

    assert layer.built is True

    expected_shape = (32,)

    assert layer.gamma.shape == expected_shape
    assert layer.beta.shape == expected_shape
    assert layer.moving_mean.shape == expected_shape
    assert layer.moving_variance.shape == expected_shape

    assert layer.gamma.requires_grad is True
    assert layer.moving_mean.requires_grad is False

def test_batch_norm_invalid_axis():
    layer = BatchNormalization(axis=0)
    with pytest.raises(ValueError, match="cannot be applied to the batch axis"):
        layer.build(input_shape=(32, 64, 64), device="cpu")

def test_batch_norm_compute_output_shape():
    layer = BatchNormalization()
    in_shape = (64, 128, 128)
    out_shape = layer.compute_output_shape(in_shape)

    assert out_shape == in_shape

def test_batch_norm_negative_axis_resolution():
    layer = BatchNormalization(axis=-1)
    # 2D input (N, features), input_shape passed to build is (features,)
    layer.build(input_shape=(128,), device="cpu")

    assert layer.gamma.shape == (128,)

def test_built_batch_norm_checks_feature_count_in_output_shape():
    layer = BatchNormalization(axis=1)
    layer.build((2, 3, 4), device="cpu")

    assert layer.compute_output_shape((2, 5, 6)) == (2, 5, 6)
    with pytest.raises(ValueError, match="feature count must match BatchNormalization weights"):
        layer.compute_output_shape((3, 5, 6))
