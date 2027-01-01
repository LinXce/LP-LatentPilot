"""Load optional runtime kernels and launch on the caller's current CUDA stream."""

from threading import local

import torch

_thread = local()


def compile_kernel(source, name, *, arch_specific=False):
    """Called under the device guard belonging to the training session."""
    index = torch.cuda.current_device()
    options = {}
    if arch_specific:
        # PTX conversions such as E2M1x2 require the architecture-specific
        # target. Compile only for the current GPU, never reuse across devices.
        major, minor = torch.cuda.get_device_capability(index)
        options["compute_capability"] = f"{major}{minor}a"
    kernel = torch.cuda._compile_kernel(source, name, **options)

    def launch(*, grid, block, args):
        if torch.cuda.current_device() != index:
            with torch.cuda.device(index):
                return kernel(grid=grid, block=block, args=args)
        # A fresh autograd thread may report the right ordinal yet have no
        # current driver context. A device guard alone can be a no-op here.
        if getattr(_thread, "index", None) != index:
            torch.cuda.set_device(index)
            _thread.index = index
        return kernel(grid=grid, block=block, args=args)

    return launch
