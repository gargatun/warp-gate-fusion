"""NumPy reference for the six high bits of a 22-qubit state."""
import numpy as np


def inputs():
    samples = np.random.default_rng(7).standard_normal((2**22, 2), dtype=np.float32)
    norm = np.sqrt(np.sum(samples * samples, dtype=np.float64))
    state = samples.view(np.complex64).ravel() / np.float32(norm)

    draws = np.random.default_rng(42).standard_normal((6, 2, 4, 4))
    matrices = draws[:, 0] + 1j * draws[:, 1]
    gates, _ = np.linalg.qr(matrices)
    return state, gates.astype(np.complex64)


def apply(state, matrix, pair):
    first = np.moveaxis(state, pair, (0, 1))
    updated = matrix @ first.reshape(4, -1)
    return np.moveaxis(updated.reshape(first.shape), (0, 1), pair)


def reference(state, gates):
    # Axes A, B, C, D, E, F, followed by the independent group number.
    x = state.astype(np.complex128).reshape(2, 2, 2, 2, 2, 2, -1)
    ab, bc, cd, de, ef, fa = gates.astype(np.complex128)
    x = apply(x, ab, (0, 1))
    x = apply(x, bc, (1, 2))
    x = apply(x, cd, (2, 3))
    x = apply(x, de, (3, 4))
    x = apply(x, ef, (4, 5))
    x = apply(x, fa, (5, 0))
    return x.ravel()


def triple(first, second, third):
    # Apply three neighboring gates to every column of a 16 x 16 identity.
    basis = np.eye(16, dtype=np.complex128).reshape(2, 2, 2, 2, 16)
    basis = apply(basis, first, (0, 1))
    basis = apply(basis, second, (1, 2))
    basis = apply(basis, third, (2, 3))
    return basis.reshape(16, 16).astype(np.complex64)
