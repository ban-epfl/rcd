"""Generators of random DAGs and synthetic data. They use NumPy's global random state (``np.random.seed``)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def gen_er_dag_adj_mat(num_vars: int, edge_prob: float) -> np.ndarray:
    """Sample a random DAG from the Erdős–Rényi model.

    Parameters
    ----------
    num_vars : int
        Number of variables.
    edge_prob : float
        Probability of an edge between any two variables.

    Returns
    -------
    np.ndarray
        Boolean adjacency matrix, where entry ``(i, j)`` is ``True`` if there is an edge ``i -> j``.
    """

    # edges only go from smaller to larger indices, which rules out cycles
    adj_mat = np.triu(np.random.rand(num_vars, num_vars) < edge_prob, k=1)

    # shuffle the variables, so that their indices say nothing about the causal order
    perm = np.random.permutation(num_vars)
    return adj_mat[np.ix_(perm, perm)]


def gen_gaussian_data(
    dag_adj_mat: np.ndarray,
    num_samples: int,
    return_numpy: bool = False,
) -> pd.DataFrame | np.ndarray:
    """Sample from a linear Gaussian model with a given causal graph.

    Follows Section 9.1.2 of the paper: each variable is a weighted sum of its parents plus Gaussian noise. The edge
    weights are uniform on ``[-1.5, -1]`` and ``[1, 1.5]``, and the noise standard deviations on ``[0.7, 1.2]``.

    Parameters
    ----------
    dag_adj_mat : np.ndarray
        Adjacency matrix of the DAG, where entry ``(i, j)`` is nonzero if there is an edge ``i -> j``.
    num_samples : int
        Number of samples.
    return_numpy : bool
        Return a NumPy array instead of a DataFrame.

    Returns
    -------
    pandas.DataFrame or np.ndarray
        Data with one column per variable.
    """

    num_vars = dag_adj_mat.shape[0]
    noise = np.random.normal(size=(num_samples, num_vars)) * np.random.uniform(0.7, 1.2, size=num_vars)
    signs = np.random.choice([-1, 1], size=(num_vars, num_vars))
    weights = (dag_adj_mat != 0) * signs * np.random.uniform(1, 1.5, size=(num_vars, num_vars))

    # the rows x of the data satisfy x = x @ weights + noise
    data = noise @ np.linalg.inv(np.eye(num_vars) - weights)
    return data if return_numpy else pd.DataFrame(data)
