"""Two prepared cuStateVec calls, one on ABCD and one on DEFA."""
import cupy as cp
import numpy as np
from cuquantum import ComputeType, cudaDataType
from cuquantum.bindings import custatevec as sv

from reference import triple


def prepare(handle, state, matrix, targets):
    weights = cp.asarray(matrix)
    bits = np.array(targets, dtype=np.int32)
    dtype = int(cudaDataType.CUDA_C_32F)
    layout = int(sv.MatrixLayout.ROW)
    compute = int(ComputeType.COMPUTE_32F)
    size = sv.apply_matrix_get_workspace_size(
        handle, dtype, 22, weights.data.ptr, dtype, layout, 0, 4, 0, compute
    )
    scratch = cp.empty(size, dtype=cp.uint8)

    def launch():
        sv.apply_matrix(
            handle, state.data.ptr, dtype, 22, weights.data.ptr, dtype, layout,
            0, bits.ctypes.data, 4, 0, 0, 0, compute, scratch.data.ptr, size
        )

    return launch


def two_triples(handle, state, gates):
    ab, bc, cd, de, ef, fa = gates.astype(np.complex128)
    # A is global bit 21. cuStateVec lists the low local bit first.
    abcd = prepare(handle, state, triple(ab, bc, cd), [18, 19, 20, 21])
    defa = prepare(handle, state, triple(de, ef, fa), [21, 16, 17, 18])

    def launch():
        abcd()
        defa()
        return state

    return launch
