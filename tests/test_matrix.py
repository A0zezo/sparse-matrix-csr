import numpy as np
import pytest

from csr import CSR


def random_dense(rows=12, cols=8, density=0.25, seed=0):
    rng = np.random.default_rng(seed)
    dense = rng.normal(size=(rows, cols))
    dense[rng.random((rows, cols)) > density] = 0.0
    return dense


def test_round_trip_through_dense():
    dense = random_dense()
    assert np.allclose(CSR.from_dense(dense).to_dense(), dense)


def test_nnz_and_density():
    dense = np.array([[1.0, 0.0, 2.0], [0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    m = CSR.from_dense(dense)
    assert m.nnz == 3
    assert m.density == pytest.approx(3 / 9)
    assert m.indptr.tolist() == [0, 2, 2, 3]


def test_matvec_matches_dense():
    dense = random_dense()
    x = np.random.default_rng(1).normal(size=dense.shape[1])
    assert np.allclose(CSR.from_dense(dense).matvec(x), dense @ x)


def test_matmul_matches_dense():
    dense = random_dense(12, 8, 0.3, seed=2)
    B = np.random.default_rng(3).normal(size=(8, 5))
    assert np.allclose(CSR.from_dense(dense).matmul_dense(B), dense @ B)


def test_coo_duplicates_are_summed():
    m = CSR.from_coo([0, 0, 1], [1, 1, 0], [2.0, 3.0, 4.0], (2, 2))
    assert m.nnz == 2
    assert np.allclose(m.to_dense(), [[0.0, 5.0], [4.0, 0.0]])


def test_empty_rows_are_kept():
    m = CSR.from_coo([2], [1], [9.0], (4, 3))
    assert m.indptr.tolist() == [0, 0, 0, 1, 1]
    assert m.row(0) == {}
    assert m.row(2) == {1: 9.0}
    assert np.allclose(m.matvec(np.array([1.0, 1.0, 1.0])), [0.0, 0.0, 9.0, 0.0])


def test_transpose_round_trip():
    dense = random_dense(6, 4, 0.4, seed=4)
    m = CSR.from_dense(dense)
    assert np.allclose(m.transpose().to_dense(), dense.T)
    assert np.allclose(m.transpose().transpose().to_dense(), dense)


def test_memory_footprint_is_smaller_than_dense_for_sparse_input():
    dense = random_dense(200, 200, 0.02, seed=5)
    m = CSR.from_dense(dense)
    assert m.memory_bytes < dense.nbytes / 4


def test_validation():
    with pytest.raises(ValueError):
        CSR([1.0], [0], [0], (2, 2))
    with pytest.raises(ValueError):
        CSR([1.0, 2.0], [0], [0, 1, 2], (2, 2))
    with pytest.raises(ValueError):
        CSR.from_dense(np.zeros(4))
    with pytest.raises(ValueError):
        CSR.from_coo([0], [5], [1.0], (2, 2))
    with pytest.raises(ValueError):
        CSR.from_dense(np.eye(3)).matvec(np.zeros(2))
    with pytest.raises(IndexError):
        CSR.from_dense(np.eye(3)).row(5)


def test_zero_tolerance_keeps_tiny_values_unless_told_otherwise():
    dense = np.array([[1e-12, 0.0]])
    assert CSR.from_dense(dense).nnz == 1
    assert CSR.from_dense(dense, tol=1e-9).nnz == 0
