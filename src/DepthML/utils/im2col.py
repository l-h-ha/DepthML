from typing import Any, Tuple
import numpy as np
from numpy.lib.stride_tricks import as_strided
from .get_xp import get_xp

try:
    import cupy as cp
    from cupyx import jit
except (ModuleNotFoundError, ImportError):
    cp = None
    jit = None

###
###
###

if cp is not None:
    @jit.rawkernel()
    def im2col_kernel(x, cols, N, C, H, W, out_h, out_w, kh, kw, stride, padding, zero):
        """
        Copy padded image patches into columns on CUDA.
        """
        n_rows = C * kh * kw
        n_cols = N * out_h * out_w
        total_elements = n_rows * n_cols

        idx = int(jit.blockIdx.x * jit.blockDim.x + jit.threadIdx.x)

        if idx < total_elements:
            row = idx // n_cols
            col = idx % n_cols

            kx = row % kw
            ky = (row // kw) % kh
            c = row // (kw * kh)

            ox = col % out_w
            oy = (col // out_w) % out_h
            n = col // (out_w * out_h)

            h_in = oy * stride - padding + ky
            w_in = ox * stride - padding + kx

            if (h_in >= 0) and (h_in < H) and (w_in >= 0) and (w_in < W):
                cols[idx] = x[n, c, h_in, w_in]
            else:
                cols[idx] = zero

    @jit.rawkernel()
    def col2im_kernel(cols, dx, N, C, H, W, out_h, out_w, kh, kw, stride, padding):
        """
        Accumulate columns into image pixels with atomic additions.
        """
        n_rows = C * kh * kw
        n_cols = N * out_h * out_w
        total_elements = n_rows * n_cols

        idx = int(jit.blockIdx.x * jit.blockDim.x + jit.threadIdx.x)

        if idx < total_elements:
            row = idx // n_cols
            col = idx % n_cols

            kx = row % kw
            ky = (row // kw) % kh
            c = row // (kw * kh)

            ox = col % out_w
            oy = (col // out_w) % out_h
            n = col // (out_w * out_h)

            h_in = oy * stride - padding + ky
            w_in = ox * stride - padding + kx

            if (h_in >= 0) and (h_in < H) and (w_in >= 0) and (w_in < W):
                jit.atomic_add(dx, (n, c, h_in, w_in), cols[idx])

###
###
###

def _output_shape(H, W, field_height, field_width, padding, stride):
    if field_height < 1 or field_width < 1:
        raise ValueError("Kernel dimensions must be positive.")

    if padding < 0 or stride < 1:
        raise ValueError("Padding must be nonnegative and stride must be positive.")

    out_h = (H + 2 * padding - field_height) // stride + 1
    out_w = (W + 2 * padding - field_width) // stride + 1

    if out_h < 0 or out_w < 0:
        raise ValueError("Kernel exceeds the padded input size.")

    return out_h, out_w

def im2col(
    x: Any, field_height: int, field_width: int, padding: int = 1, stride: int = 1
):
    """
    Flatten sliding NCHW image patches into columns.

    Parameters
    ----------
    x : array_like
        Input of shape (N, C, H, W).
    field_height, field_width : int
        Kernel dimensions.
    padding, stride : int, optional
        Zero padding on each side and window step.

    Returns
    -------
    array_like
        Shape (C * kh * kw, N * out_h * out_w).
    """
    N, C, H, W = x.shape
    out_h, out_w = _output_shape(H, W, field_height, field_width, padding, stride)
    column_shape = (C * field_height * field_width, N * out_h * out_w)

    if get_xp(x) is not np:
        cols = cp.empty(column_shape, dtype=x.dtype)

        if cols.size == 0:
            return cols

        threads = 512
        blocks = (cols.size + threads - 1) // threads

        im2col_kernel(
            (blocks,),
            (threads,),
            (
                x,
                cols.reshape(-1),
                N,
                C,
                H,
                W,
                out_h,
                out_w,
                field_height,
                field_width,
                stride,
                padding,
                x.dtype.type(0),
            ),
        )

        return cols

    p = padding
    x_padded = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode="constant")

    shape = (N, C, field_height, field_width, out_h, out_w)
    strides = (
        x_padded.strides[0],
        x_padded.strides[1],
        x_padded.strides[2],
        x_padded.strides[3],
        x_padded.strides[2] * stride,
        x_padded.strides[3] * stride,
    )

    cols = as_strided(x_padded, shape=shape, strides=strides)

    # (N, C, kh, kw, out_h, out_w) -> (C, kh, kw, N, out_h, out_w)
    return cols.transpose(1, 2, 3, 0, 4, 5).reshape(column_shape)

def col2im(
    cols: Any,
    x_shape: Tuple[int, ...],
    field_height: int,
    field_width: int,
    padding: int = 1,
    stride: int = 1,
):
    """
    Accumulate patch columns into the image.

    Parameters
    ----------
    cols : array_like
        Column matrix returned by im2col.
    x_shape : tuple[int, ...]
        Target shape (N, C, H, W).
    field_height, field_width : int
        Kernel dimensions.
    padding, stride : int, optional
        Zero padding and step used by im2col.

    Returns
    -------
    array_like
        Accumulated image of shape x_shape.
    """
    N, C, H, W = x_shape
    out_h, out_w = _output_shape(H, W, field_height, field_width, padding, stride)
    column_shape = (C * field_height * field_width, N * out_h * out_w)

    if cols.shape != column_shape:
        raise ValueError(f"cols must have shape {column_shape}.")

    xp = get_xp(cols)

    if xp is not np:
        dx = cp.zeros(x_shape, dtype=cols.dtype)

        if cols.size == 0:
            return dx

        threads = 512
        blocks = (cols.size + threads - 1) // threads

        col2im_kernel(
            (blocks,),
            (threads,),
            (
                cols.reshape(-1),
                dx,
                N,
                C,
                H,
                W,
                out_h,
                out_w,
                field_height,
                field_width,
                stride,
                padding,
            ),
        )

        return dx

    H_pad, W_pad = H + 2 * padding, W + 2 * padding
    x_padded = np.zeros((N, C, H_pad, W_pad), dtype=cols.dtype)
    cols_reshaped = cols.reshape(C, field_height, field_width, N, out_h, out_w)

    for r in range(field_height):
        for c in range(field_width):
            patch_grad = cols_reshaped[:, r, c, :, :]
            patch_grad = patch_grad.transpose(1, 0, 2, 3)

            x_padded[
                :, :, r : r + stride * out_h : stride, c : c + stride * out_w : stride
            ] += patch_grad

    if padding == 0:
        return x_padded

    return x_padded[:, :, padding:-padding, padding:-padding]
