from typing import Any, Tuple
from .base_layer import BaseLayer
from ..typing import tensor_types
from ..utils.im2col import im2col, col2im
from ..utils import get_xp
from ..utils._grad import is_grad_enabled
from depthtensor import Tensor, Function
from depthtensor._core.utils import _accumulate_operand_grad

###
###
###

class MaxPool2DFunc(Function):
    """
    Take the maximum within each 2D window.
    """

    def link(
        self,
        y: Tensor,
        x: Tensor,
        kernel_size: int,
        stride: int,
        padding: int,
        cache: Any,
    ):
        """
        Route gradients to the saved maxima.

        Parameters
        ----------
        y, x : Tensor
            Output and input tensors.
        kernel_size, stride, padding : int
            Window size, step, and zero padding.
        cache : dict
            Max indices and input shape.
        """

        x_shape = cache["x_shape"]
        max_idx = cache["max_idx"]
        version = x._version

        def grad_fn() -> None:
            if not x.requires_grad:
                return

            x._check_backward_version(version)

            if y.grad is None:
                y.zero_grad()

            dout = y.grad
            xp = get_xp(dout)
            N, C, out_h, out_w = dout.shape

            dout_flat = dout.transpose(1, 0, 2, 3).reshape(C, N * out_h * out_w)
            dcol_reshaped = xp.zeros(
                (C, kernel_size * kernel_size, N * out_h * out_w), dtype=dout.dtype
            )

            xp.put_along_axis(
                dcol_reshaped, max_idx[:, None, :], dout_flat[:, None, :], axis=1
            )

            dcol = dcol_reshaped.reshape(C * kernel_size * kernel_size, N * out_h * out_w)
            dx = col2im(dcol, x_shape, kernel_size, kernel_size, padding, stride)
            _accumulate_operand_grad(x, dx)

        y.prev = (x,) if x.requires_grad else ()
        y.grad_fn = grad_fn

    def __call__(
        self, x: Tensor, kernel_size: int, stride: int = None, padding: int = 0
    ) -> Tensor:
        """
        Pool each input channel separately.

        Parameters
        ----------
        x : Tensor
            Input of shape (N, C, H, W).
        kernel_size : int, optional
            Height and width of the window.
        stride : int or None, optional
            Window step. None uses kernel_size.
        padding : int, optional
            Zeros added on each side.

        Returns
        -------
        Tensor
            Output of shape (N, C, H_out, W_out).
        """
        if stride is None:
            stride = kernel_size

        col = im2col(x.data, kernel_size, kernel_size, padding, stride)
        N, C, H, W = x.shape
        out_h = (H + 2 * padding - kernel_size) // stride + 1
        out_w = (W + 2 * padding - kernel_size) // stride + 1

        col_reshaped = col.reshape(C, kernel_size * kernel_size, N * out_h * out_w)
        out_data = col_reshaped.max(axis=1)

        out_reshaped = out_data.reshape(C, N, out_h, out_w).transpose(1, 0, 2, 3)
        y = Tensor(out_reshaped, requires_grad=x.requires_grad and is_grad_enabled(), device=x.device)

        if y.requires_grad:
            max_idx = col_reshaped.argmax(axis=1)
            cache = {"max_idx": max_idx, "x_shape": x.shape}
            self.link(y, x, kernel_size, stride, padding, cache)

        return y

###
###
###

pool_op = MaxPool2DFunc()

class MaxPooling2D(BaseLayer):
    """
    Downsample NCHW inputs by window maxima.
    """

    def __init__(
        self,
        kernel_size: int = 2,
        stride: int = None,
        padding: int = 0,
        name: str = "max_pool_2d",
        training: bool = True,
    ) -> None:
        """
        Set the pooling window.

        Parameters
        ----------
        kernel_size : int, optional
            Height and width of the window.
        stride : int or None, optional
            Window step. None uses kernel_size.
        padding : int, optional
            Zeros added on each side.
        name : str, optional
            Layer name.
        training : bool, optional
            Initial training mode.
        """
        super().__init__(name=name, training=training)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def __call__(self, X: Tensor, **kwargs: Any) -> Tensor:
        """
        Apply max pooling.

        Parameters
        ----------
        X : Tensor
            Input of shape (N, C, H, W).

        Returns
        -------
        Tensor
            Output of shape (N, C, H_out, W_out).
        """
        return pool_op(X, self.kernel_size, self.stride, self.padding)

    def build(
        self,
        input_shape: Tuple[int, ...],
        device: tensor_types.Device,
        **kwargs: Any,
    ) -> None:
        """
        Mark the layer as built.
        """
        self.built = True

    def compute_output_shape(
        self, input_shape: Tuple[int, ...], **kwargs
    ) -> Tuple[int, ...]:
        """
        Compute the pooled shape.

        Parameters
        ----------
        input_shape : tuple[int, ...]
            Sample shape (C, H, W).

        Returns
        -------
        tuple[int, ...]
            Output sample shape (C, H_out, W_out).
        """
        c, h, w = input_shape
        stride = self.stride if self.stride is not None else self.kernel_size
        h_out = (h - self.kernel_size + 2 * self.padding) // stride + 1
        w_out = (w - self.kernel_size + 2 * self.padding) // stride + 1
        return (c, h_out, w_out)
