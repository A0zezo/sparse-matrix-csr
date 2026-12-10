"""Compressed sparse row matrices: build, matvec, sparse-dense matmul, transpose.

Deliberately small: one class, numpy arrays underneath, no scipy. The point is
that the storage format and the inner loops are visible.
"""
from __future__ import annotations

import numpy as np


class CSR:
    def __init__(self, data, indices, indptr, shape):
        self.data = np.asarray(data, dtype=np.float64)
        self.indices = np.asarray(indices, dtype=np.int32)
        self.indptr = np.asarray(indptr, dtype=np.int32)
        self.shape = tuple(shape)
        if len(self.shape) != 2:
            raise ValueError("shape must be 2-D")
        rows, cols = self.shape
        if len(self.indptr) != rows + 1:
            raise ValueError("indptr must have len(rows) + 1 entries")
        if len(self.data) != len(self.indices):
            raise ValueError("data and indices must be the same length")
        if self.indptr[-1] != len(self.data):
            raise ValueError("indptr[-1] must equal the number of stored values")
        if np.any(np.diff(self.indptr) < 0):
            raise ValueError("indptr must be non-decreasing")
        if len(self.indices) and (self.indices.min() < 0 or self.indices.max() >= cols):
            raise ValueError("column index out of range")

    # ---------- construction ----------
    @classmethod
    def from_dense(cls, dense, tol: float = 0.0):
        dense = np.asarray(dense, dtype=np.float64)
        if dense.ndim != 2:
            raise ValueError("dense input must be 2-D")
        rows, cols = dense.shape
        data, indices, indptr = [], [], [0]
        for i in range(rows):
            nz = np.nonzero(np.abs(dense[i]) > tol)[0]
            data.extend(dense[i, nz])
            indices.extend(nz)
            indptr.append(len(data))
        return cls(data, indices, indptr, (rows, cols))

    @classmethod
    def from_coo(cls, rows, cols, values, shape, sum_duplicates: bool = True):
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        values = np.asarray(values, dtype=np.float64)
        if not (len(rows) == len(cols) == len(values)):
            raise ValueError("rows, cols and values must be the same length")
        n_rows, n_cols = shape
        if len(rows) and (rows.min() < 0 or rows.max() >= n_rows):
            raise ValueError("row index out of range")
        if len(cols) and (cols.min() < 0 or cols.max() >= n_cols):
            raise ValueError("column index out of range")
        if sum_duplicates and len(rows):
            summed = {}
            for r, c, v in zip(rows, cols, values):
                key = (int(r), int(c))
                summed[key] = summed.get(key, 0.0) + v
            rows = np.array([k[0] for k in summed], dtype=np.int64)
            cols = np.array([k[1] for k in summed], dtype=np.int64)
            values = np.array(list(summed.values()), dtype=np.float64)
        order = np.lexsort((cols, rows))
        rows, cols, values = rows[order], cols[order], values[order]
        indptr = np.zeros(n_rows + 1, dtype=np.int32)
        np.add.at(indptr, rows + 1, 1)
        indptr = np.cumsum(indptr).astype(np.int32)
        return cls(values, cols, indptr, shape)

    # ---------- basics ----------
    @property
    def nnz(self) -> int:
        return int(len(self.data))

    @property
    def density(self) -> float:
        total = self.shape[0] * self.shape[1]
        return 0.0 if total == 0 else self.nnz / total

    @property
    def memory_bytes(self) -> int:
        """Stored arrays only: float64 values, int32 indices and indptr."""
        return self.data.nbytes + self.indices.nbytes + self.indptr.nbytes

    def to_dense(self) -> np.ndarray:
        out = np.zeros(self.shape, dtype=np.float64)
        for i in range(self.shape[0]):
            start, end = self.indptr[i], self.indptr[i + 1]
            out[i, self.indices[start:end]] = self.data[start:end]
        return out

    def row(self, i: int) -> dict:
        if not 0 <= i < self.shape[0]:
            raise IndexError("row out of range")
        start, end = self.indptr[i], self.indptr[i + 1]
        return {int(c): float(v) for c, v in zip(self.indices[start:end], self.data[start:end])}

    # ---------- products ----------
    def matvec(self, x) -> np.ndarray:
        """Sparse matrix times a dense vector, vectorised over the stored values."""
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (self.shape[1],):
            raise ValueError(f"expected a vector of length {self.shape[1]}, got {x.shape}")
        if self.nnz == 0:
            return np.zeros(self.shape[0], dtype=np.float64)
        row_of_value = np.repeat(np.arange(self.shape[0]), np.diff(self.indptr))
        return np.bincount(row_of_value, weights=self.data * x[self.indices],
                           minlength=self.shape[0])

    def matvec_rowwise(self, x) -> np.ndarray:
        """The same product with one Python iteration per row. Kept for comparison."""
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (self.shape[1],):
            raise ValueError(f"expected a vector of length {self.shape[1]}, got {x.shape}")
        out = np.zeros(self.shape[0], dtype=np.float64)
        for i in range(self.shape[0]):
            start, end = self.indptr[i], self.indptr[i + 1]
            if start != end:
                out[i] = self.data[start:end] @ x[self.indices[start:end]]
        return out

    def matmul_dense(self, B) -> np.ndarray:
        B = np.asarray(B, dtype=np.float64)
        if B.ndim == 1:
            return self.matvec(B)
        if B.shape[0] != self.shape[1]:
            raise ValueError(f"cannot multiply {self.shape} by {B.shape}")
        out = np.zeros((self.shape[0], B.shape[1]), dtype=np.float64)
        if self.nnz == 0:
            return out
        row_of_value = np.repeat(np.arange(self.shape[0]), np.diff(self.indptr))
        contrib = self.data[:, None] * B[self.indices]
        for j in range(B.shape[1]):
            out[:, j] = np.bincount(row_of_value, weights=contrib[:, j],
                                    minlength=self.shape[0])
        return out

    def __matmul__(self, other):
        if isinstance(other, CSR):
            return self.to_dense() @ other.to_dense()
        return self.matmul_dense(other)

    def transpose(self) -> "CSR":
        rows, cols = self.shape
        coo_rows, coo_cols, coo_vals = [], [], []
        for i in range(rows):
            start, end = self.indptr[i], self.indptr[i + 1]
            coo_rows.extend(self.indices[start:end])
            coo_cols.extend([i] * (end - start))
            coo_vals.extend(self.data[start:end])
        return CSR.from_coo(coo_rows, coo_cols, coo_vals, (cols, rows), sum_duplicates=False)

    def __repr__(self):
        return f"CSR(shape={self.shape}, nnz={self.nnz}, density={self.density:.4f})"
