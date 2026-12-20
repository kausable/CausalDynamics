import numpy as np

from causaldynamics.data_io import create_dynsys_dataset, create_output_dataset
from causaldynamics.utils import check_confounders, process_confounders


def test_process_confounders_drops_common_cause_on_3node_scm():
    """On coupled SCMs (A[i, j] = 1 for i -> j), drop confounder 2, not sink 0."""
    # Canonical 3-node confounded SCM: 2 -> 0, 2 -> 1, 1 -> 0
    A = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=int)
    ts = np.zeros((10, 3, 2), dtype=np.float32)
    ds = create_output_dataset(adjacency_matrix=A, time_series=ts, verbose=False)

    assert check_confounders(ds) is True
    out = process_confounders(ds)
    assert list(out.coords["node"].values) == [0, 1]
    assert list(out.coords["node_in"].values) == [0, 1]
    assert list(out.coords["node_out"].values) == [0, 1]


def test_process_confounders_drops_common_cause_on_4node_scm():
    """On 4-node SCM (3 -> 1, 3 -> 2, 1 -> 0, 2 -> 0), drop node 3, not sink 0."""
    A = np.array(
        [
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
            [0, 1, 1, 0],
        ],
        dtype=int,
    )
    ts = np.zeros((10, 4, 2), dtype=np.float32)
    ds = create_output_dataset(adjacency_matrix=A, time_series=ts, verbose=False)

    assert check_confounders(ds) is True
    out = process_confounders(ds)
    assert list(out.coords["node"].values) == [0, 1, 2]
    assert list(out.coords["node_in"].values) == [0, 1, 2]
    assert list(out.coords["node_out"].values) == [0, 1, 2]


def test_check_and_process_confounders_ignore_collider_only_scm():
    """A collider (1 -> 0, 2 -> 0) has in-degree 2 on node 0, not a confounder."""
    A = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=int)
    ts = np.zeros((10, 3, 2), dtype=np.float32)
    ds = create_output_dataset(adjacency_matrix=A, time_series=ts, verbose=False)

    assert check_confounders(ds) is False
    out = process_confounders(ds)
    assert list(out.coords["node"].values) == [0, 1, 2]


def test_process_confounders_preserves_jacobian_convention_on_dynsys():
    """Single dynamical systems store Jacobian J[i, j] = df_i/dx_j (j -> i)."""
    # dim 0 drives dim 1 and dim 2 (off-diagonal column 0 has two 1s)
    J = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1]], dtype=int)
    ts = np.zeros((10, 2, 3), dtype=np.float32)
    ds = create_dynsys_dataset(adjacency_matrix=J, time_series=ts, verbose=False)

    assert check_confounders(ds) is True
    out = process_confounders(ds)
    assert list(out.coords["dim"].values) == [1, 2]
    assert list(out.coords["dim_in"].values) == [1, 2]
    assert list(out.coords["dim_out"].values) == [1, 2]
