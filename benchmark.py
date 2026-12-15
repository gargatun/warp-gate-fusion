"""One fixed circuit. Run this file once in a fresh Python process."""
from pathlib import Path
from statistics import median
from timeit import repeat

import cupy as cp
import numpy as np
from cuquantum.bindings import custatevec as sv

from baseline import two_triples
from reference import inputs, reference

state, gates = inputs()
expected = reference(state, gates)
stream = cp.cuda.get_current_stream()
original = cp.asarray(state)
x = original.copy()
y = cp.empty_like(x)

# Every column contains the same 64-row transformation.
dense = reference(np.eye(64), gates).reshape(64, 64)
matrix = cp.asarray(dense, dtype=cp.complex64)


def cupy_dense():
    cp.matmul(matrix, x.reshape(64, -1), out=y.reshape(64, -1))
    return y


handle = sv.create()
sv.set_stream(handle, stream.ptr)
nvidia = two_triples(handle, x, gates)

source = Path(__file__).with_name("kernel.cu").read_text()
module = cp.RawModule(code=source, options=("--std=c++17",))
kernel = module.get_function("fuse")
weights = cp.ndarray((6, 4, 4), dtype=cp.complex64, memptr=module.get_global("U"))
weights.set(gates)


def fused():
    # 4096 blocks x 128 threads x 8 amplitudes = 2**22.
    kernel((4096,), (128,), (x, y))
    return y


def reset():
    cp.copyto(x, original)
    stream.synchronize()


def measure(operation):
    reset()
    result = cp.asnumpy(operation())
    error = np.linalg.norm(result - expected) / np.linalg.norm(expected)

    def call():
        operation()
        stream.synchronize()

    seconds = repeat(call, setup=reset, number=1, repeat=31)
    return median(seconds) * 1e6, error


print("GPU", cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"])
print("Median Python call in microseconds, relative L2 error")
print("CuPy dense", measure(cupy_dense))
print("cuStateVec", measure(nvidia))
print("Warp fusion", measure(fused))
sv.destroy(handle)
