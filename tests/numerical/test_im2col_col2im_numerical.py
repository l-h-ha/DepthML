import numpy as np
import pytest

from depthml.utils.im2col import im2col, col2im

@pytest.mark.parametrize("dtype", [np.bool_, np.uint8, np.int32])
def test_cuda_im2col_pads_with_input_dtype(dtype):
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("CUDA is unavailable.")

    x = np.arange(12, dtype=np.uint8).reshape(1, 1, 3, 4).astype(dtype)
    expected = im2col(x, field_height=2, field_width=2, padding=1)
    cols = im2col(cp.asarray(x), field_height=2, field_width=2, padding=1)

    assert cols.dtype == expected.dtype
    np.testing.assert_array_equal(cols.get(), expected)

def test_im2col_basic_extraction():
    x = np.array(
        [[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]]], dtype=np.float32
    )

    cols = im2col(x, field_height=2, field_width=2, padding=0, stride=1)

    # Rows index kernel offsets. Columns index patches.
    assert cols.shape == (4, 4)

    expected_cols = np.array(
        [
            [1.0, 2.0, 4.0, 5.0],  # kh=0, kw=0 (top-left of each patch)
            [2.0, 3.0, 5.0, 6.0],  # kh=0, kw=1 (top-right of each patch)
            [4.0, 5.0, 7.0, 8.0],  # kh=1, kw=0 (bottom-left of each patch)
            [5.0, 6.0, 8.0, 9.0],  # kh=1, kw=1 (bottom-right of each patch)
        ],
        dtype=np.float32,
    )

    np.testing.assert_allclose(cols, expected_cols)

def test_col2im_basic_accumulation():
    cols = np.ones((4, 4), dtype=np.float32)
    x_shape = (1, 1, 3, 3)

    dx = col2im(cols, x_shape, field_height=2, field_width=2, padding=0, stride=1)

    # The center belongs to four patches, edges to two, and corners to one.
    expected_dx = np.array(
        [[[[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]]], dtype=np.float32
    )

    assert dx.shape == x_shape
    np.testing.assert_allclose(dx, expected_dx)

def test_im2col_with_padding_and_stride():
    x = np.arange(1, 17, dtype=np.float32).reshape(1, 1, 4, 4)

    cols = im2col(x, field_height=3, field_width=3, padding=1, stride=2)

    assert cols.shape == (9, 4)

    # The first patch has zero padding above and to the left.
    expected_first_patch = np.array(
        [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 5.0, 6.0], dtype=np.float32
    )

    np.testing.assert_allclose(cols[:, 0], expected_first_patch)

def test_col2im_with_padding_and_stride():
    cols = np.ones((9, 4), dtype=np.float32)
    x_shape = (1, 1, 4, 4)

    dx = col2im(cols, x_shape, field_height=3, field_width=3, padding=1, stride=2)

    assert dx.shape == x_shape

    # The top-left pixel belongs to one patch.
    assert dx[0, 0, 0, 0] == 1.0

def test_im2col_multi_channel():
    x = np.ones((1, 2, 3, 3), dtype=np.float32)
    x[0, 1, :, :] = 2.0

    cols = im2col(x, field_height=2, field_width=2, padding=0, stride=1)

    assert cols.shape == (8, 4)

    # Each channel contributes four rows.
    np.testing.assert_allclose(cols[:4, :], 1.0)
    np.testing.assert_allclose(cols[4:, :], 2.0)
