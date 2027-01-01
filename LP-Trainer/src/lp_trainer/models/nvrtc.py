"""Load optional runtime kernels and launch on the caller's current CUDA stream."""

from threading import local

import torch

_thread = local()


def compile_kernel(source, name):
    """Called under the device guard belonging to the training session."""
    index = torch.cuda.current_device()
    kernel = torch.cuda._compile_kernel(source, name)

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
