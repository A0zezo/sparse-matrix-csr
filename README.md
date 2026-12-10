# sparse-matrix-csr

Compressed sparse row matrices with no scipy: build from dense or COO, row access, matvec,
sparse-times-dense matmul and transpose. The storage format and the inner loops are the point, and
the demo measures what the format buys and what it costs.

## Layout

```
csr/matrix.py        CSR with validation, from_dense, from_coo, matvec, matvec_rowwise,
                     matmul_dense, transpose
tests/test_matrix.py 10 tests against dense numpy, including duplicates, empty rows and validation
demo.py              the runs whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py` on 2000x2000 matrices:

```
matrix: 2000 x 2000, float64 dense = 30.5 MiB
 density      nnz  csr MiB   ratio  build ms  dense mv ms  csr mv ms  speedup
  0.1002   400645     4.59    0.15      67.8         1.08       2.23     0.49x
        row loop for the same matrix: 4.25 ms (0.26x vs dense)
  0.0100    40075     0.47    0.02      14.9         1.10       0.19     5.68x
        row loop for the same matrix: 3.10 ms (0.35x vs dense)
  0.0010     3954     0.05    0.00      10.3         1.10       0.03    35.49x
        row loop for the same matrix: 2.66 ms (0.41x vs dense)

correctness spot check at density 0.01:
  max abs difference, matvec: 3.55e-15
  max abs difference, sparse x dense (n x 4): 5.33e-15
  transpose round trip exact: True
```

`python -m pytest -q`:

```
10 passed in 0.05s
```

## What the numbers say

- Memory is where CSR always wins: 4.59 MiB against 30.5 MiB dense at 10 percent density, 0.47 MiB
  at 1 percent, 0.05 MiB at 0.1 percent.
- Speed depends on how sparse you are. At 10 percent density the dense BLAS product wins (CSR is
  0.49x its speed); at 1 percent CSR is 5.7x faster and at 0.1 percent 35x faster. The crossover is
  somewhere between 1 and 10 percent on this machine.
- The vectorised matvec matters more than the format. The same product written as a Python loop
  over rows takes 4.25, 3.10 and 2.66 ms at the three densities, slower than dense every time; the
  bincount version takes 2.23, 0.19 and 0.03 ms. Per-row loop overhead swamps the arithmetic.
- Correctness is exact to floating point: the maximum difference against dense is 3.6e-15 for
  matvec and 5.3e-15 for sparse-times-dense, and the double transpose round trip is bit-identical.

## Limits

- Only matvec and sparse-times-dense. No sparse-sparse products, no slicing, no incremental
  assembly.
- `matvec` rebuilds a row-index array on every call, an allocation proportional to nnz. Caching it
  would make the matrix objects larger than the memory accounting claims.
- Building from dense is a Python loop over rows and takes 10 to 70 ms for 2000x2000. Fine once,
  wrong for a hot path.
- int32 indices, so matrices with more than 2 billion stored values are out of scope. Timings are
  one machine with a warm BLAS.
