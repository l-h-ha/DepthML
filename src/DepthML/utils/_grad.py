try:
    from depthtensor.grad_mode import is_grad_enabled, no_grad
except ModuleNotFoundError as exc:
    if exc.name != "depthtensor.grad_mode":
        raise

    HAS_GRAD_MODE = False

    def is_grad_enabled() -> bool:
        return True

    def no_grad():
        raise RuntimeError("Install the current DepthTensor build to use no_grad().")
else:
    HAS_GRAD_MODE = True
