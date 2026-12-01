from typing import Any, Tuple

from .base_layer import BaseLayer
from ..typing import tensor_types, InitializerLike
from ..initializers import GlorotUniform, Zeros
from ..utils import get_xp
from ..utils._grad import is_grad_enabled
from ..utils.im2col import im2col, col2im
from depthtensor import Tensor, Function
from depthtensor._core.utils import _accumulate_operand_grad

###
###
###

class Conv2DFunc(Function):
    """
    Compute 2D cross-correlation.
    """
    def link(
        self,
        y: Tensor,
        x: Tensor,
        w: Tensor,
        b: Tensor | None,
        stride: int,
        pad: int,
        cache: dict,
    ) -> None:
        """
        Attach convolution gradients.

        Parameters
        ----------
        y, x, w : Tensor
            Output, input, and filters.
        b : Tensor or None
            Bias.
        stride, pad : int
            Window step and padding.
        cache : dict
            Saved input columns.
        """
        versions = tuple((p, p._version) for p in (x, w, b) if p is not None)
        x_col = cache["x_col"] if w.requires_grad else None
        x_shape = x.shape
        bias = b if b is not None and b.requires_grad else None
        F, _, kH, kW = w.shape
        w_flat = w.data.reshape(F, -1).copy() if x.requires_grad else None

        def grad_fn() -> None:
            for operand, version in versions:
                operand._check_backward_version(version)

            if y.grad is None:
                y.zero_grad()

            dout = y.grad
            xp = get_xp(dout)

            dout_flat = dout.transpose(1, 0, 2, 3).reshape(F, -1)

            if bias is not None and bias.requires_grad:
                _accumulate_operand_grad(bias, xp.sum(dout, axis=(0, 2, 3)))

            if x_col is not None and w.requires_grad:
                dw_flat = dout_flat @ x_col.T
                _accumulate_operand_grad(w, dw_flat.reshape(w.shape))

            if x.requires_grad and w_flat is not None:
                dx_col = w_flat.T @ dout_flat
                dx = col2im(
                    cols=dx_col,
                    x_shape=x_shape,
                    field_height=kH,
                    field_width=kW,
                    padding=pad,
                    stride=stride,
                )
                _accumulate_operand_grad(x, dx)

        y.prev = tuple(p for p in (x, w, b) if p is not None and p.requires_grad)
        y.grad_fn = grad_fn

    def __call__(
        self, x: Tensor, w: Tensor, b: Tensor | None, stride: int = 1, padding: int = 0
    ) -> Tensor:
        """
        Apply the filters and optional bias.

        Parameters
        ----------
        x : Tensor
            Input of shape (N, C, H, W).
        w : Tensor
            Filters of shape (F, C, KH, KW).
        b : Tensor or None
            Bias of shape (F,).
        stride, padding : int, optional
            Window step and zero padding.

        Returns
        -------
        Tensor
            Output of shape (N, F, H_out, W_out).
        """
        if w.device != x.device or (b is not None and b.device != x.device):
            raise ValueError("Input, weights, and bias must use the same device.")

        N, _, H, W = x.shape
        F, _, kH, kW = w.shape

        # (C*Kh*Kw, N*H_out*W_out)
        x_col = im2col(x.data, kH, kW, padding, stride)

        w_col = w.data.reshape(F, -1)
        # (F, N*H_out*W_out)
        out_col = w_col @ x_col

        if b is not None:
            dtype = get_xp(out_col).result_type(out_col.dtype, b.dtype)
            out_col = out_col.astype(dtype, copy=False)
            out_col += b.data.reshape(-1, 1)

        H_out = (H + 2 * padding - kH) // stride + 1
        W_out = (W + 2 * padding - kW) // stride + 1

        # (F, N, H, W)
        out_reshaped = out_col.reshape(F, N, H_out, W_out).transpose(1, 0, 2, 3)

        requires_grad = is_grad_enabled() and (
            x.requires_grad or w.requires_grad or (b is not None and b.requires_grad)
        )

        y = Tensor(out_reshaped, requires_grad=requires_grad, device=x.device)

        if requires_grad:
            self.link(y, x, w, b, stride, padding, {"x_col": x_col})

        return y

###
###
###

func = Conv2DFunc()

class Conv2d(BaseLayer):
    """
    Apply 2D cross-correlation to NCHW inputs.

    Parameters
    ----------
    filters : int
        Number of output channels.
    kernel_size : int
        Height and width of each filter.
    stride : int, optional
        Window step.
    padding : int, optional
        Zeros added on each side.
    weight_initializer : InitializerLike, optional
        Filter initializer.
    bias_initializer : InitializerLike, optional
        Bias initializer.
    name : str, optional
        Layer name.
    training : bool, optional
        Initial training mode.
    """
    def __init__(
        self,
        filters: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        weight_initializer: InitializerLike = GlorotUniform(),
        bias_initializer: InitializerLike = Zeros(),
        name: str = "conv2d",
        training: bool = True,
    ) -> None:
        super().__init__(name=name, training=training)

        self.filters = filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        self.w: Tensor | None = None
        self.b: Tensor | None = None

        self.weight_initializer = weight_initializer
        self.bias_initializer = bias_initializer

    def build(
        self,
        input_shape: Tuple[int, ...],
        device: tensor_types.Device,
        **kwargs: Any,
    ) -> None:
        """
        Create the filters and bias.

        Parameters
        ----------
        input_shape : tuple[int, ...]
            Sample shape (C, H, W).
        device : Device
            Tensor device.
        """
        in_channels = input_shape[0]
        w_shape = (self.filters, in_channels, self.kernel_size, self.kernel_size)

        self.w = self.weight_initializer(
            shape=w_shape, device=device, requires_grad=True
        )
        self.b = self.bias_initializer(
            shape=(self.filters,), device=device, requires_grad=True
        )

        self.built = True

    def __call__(self, X: Tensor, **kwargs: Any) -> Tensor:
        """
        Apply the filters and bias.

        Parameters
        ----------
        X : Tensor
            Input of shape (N, C, H, W).

        Returns
        -------
        Tensor
            Output of shape (N, filters, H_out, W_out).
        """
        return func(X, self.w, self.b, stride=self.stride, padding=self.padding)

    def compute_output_shape(
        self, input_shape: Tuple[int, ...], **kwargs
    ) -> Tuple[int, ...]:
        """
        Compute the convolved shape.

        Parameters
        ----------
        input_shape : tuple[int, ...]
            Sample shape (C, H, W).

        Returns
        -------
        tuple[int, ...]
            Output sample shape (filters, H_out, W_out).
        """
        c, h, w = input_shape
        if self.w is not None and c != self.w.shape[1]:
            raise ValueError("Input channels must match the Conv2d weights.")

        h_out = (h - self.kernel_size + 2 * self.padding) // self.stride + 1
        w_out = (w - self.kernel_size + 2 * self.padding) // self.stride + 1

        return (self.filters, h_out, w_out)
