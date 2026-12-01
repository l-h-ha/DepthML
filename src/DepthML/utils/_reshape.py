from depthtensor import Shape, Tensor
from depthtensor._core.storage import _shares_storage

from ._grad import is_grad_enabled

def reshape_op(x: Tensor, shape: Shape) -> Tensor:
    """Reshape a tensor and map gradients back to its original shape."""
    data = x.data.reshape(shape)
    y = Tensor(data, device=x.device, requires_grad=x.requires_grad and is_grad_enabled())

    if _shares_storage(x.data, y.data):
        y._version_counter = x._version_counter

    if y.requires_grad:
        original_shape = x.shape
        x._link_transform_backward(y, lambda grad: grad.reshape(original_shape))

    return y
