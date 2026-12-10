"""What CSR buys you, measured at three densities."""
import time

import numpy as np

from csr import CSR


def best(fn, repeats=5):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


n = 2000
rng = np.random.default_rng(0)
print(f"matrix: {n} x {n}, float64 dense = {n * n * 8 / 2 ** 20:.1f} MiB")
print(f"{'density':>8}{'nnz':>9}{'csr MiB':>9}{'ratio':>8}{'build ms':>10}{'dense mv ms':>13}{'csr mv ms':>11}{'speedup':>9}")
x = rng.normal(size=n)
for density in (0.1, 0.01, 0.001):
    dense = rng.normal(size=(n, n))
    dense[rng.random((n, n)) > density] = 0.0
    t0 = time.perf_counter()
    m = CSR.from_dense(dense)
    build_ms = (time.perf_counter() - t0) * 1000
    dense_mv = best(lambda: dense @ x)
    csr_mv = best(lambda: m.matvec(x))
    row_mv = best(lambda: m.matvec_rowwise(x))
    print(f"{m.density:>8.4f}{m.nnz:>9}{m.memory_bytes / 2 ** 20:>9.2f}"
          f"{m.memory_bytes / dense.nbytes:>8.2f}{build_ms:>10.1f}"
          f"{dense_mv * 1000:>13.2f}{csr_mv * 1000:>11.2f}{dense_mv / csr_mv:>9.2f}x")
    print(f"{'':>8}row loop for the same matrix: {row_mv * 1000:.2f} ms ({dense_mv / row_mv:.2f}x vs dense)")

print()
print("correctness spot check at density 0.01:")
dense = rng.normal(size=(n, n))
dense[rng.random((n, n)) > 0.01] = 0.0
m = CSR.from_dense(dense)
print(f"  max abs difference, matvec: {np.abs(m.matvec(x) - dense @ x).max():.2e}")
B = rng.normal(size=(n, 4))
print(f"  max abs difference, sparse x dense (n x 4): {np.abs(m.matmul_dense(B) - dense @ B).max():.2e}")
print(f"  transpose round trip exact: {np.array_equal(m.transpose().transpose().to_dense(), dense)}")
