import pytest
from functools import partial

import numpy as np
import pandas as pd
import scipy.stats as stats
from threadpoolctl import threadpool_info

from scTenifold.core._networks import _network_threshold, cal_pc_coefs, make_networks
from scTenifold.data import get_test_df


def _blas_thread_counts():
    return [entry["num_threads"] for entry in threadpool_info() if entry.get("user_api") == "blas"]


def test_cal_pc_coefs_stability():
    df = get_test_df(n_genes=100).values
    df = np.log2(df + 1)
    df = df.T  # cells x genes
    df = (df - df.mean(axis=0)) / df.std(axis=0)

    p_scipy = partial(cal_pc_coefs, method="scipy", X=df, n_comp=3, random_state=42)
    bs = [p_scipy(i) for i in range(df.shape[1])]
    p_ = partial(cal_pc_coefs, method="sklearn", X=df, n_comp=3, random_state=42)
    bs_2 = [p_(i) for i in range(df.shape[1])]

    assert all([stats.pearsonr(b1.flatten(), b2.flatten())[0] > 0.99 for b1, b2 in zip(bs, bs_2)])


def test_pc_net():
    df = get_test_df(n_genes=100)
    nets_1 = make_networks(df, n_nets=3, n_samp_cells=100, n_cpus=1)
    nets_4 = make_networks(df, n_nets=3, n_samp_cells=100, n_cpus=4)
    assert len(nets_1) == 3
    assert len(nets_4) == 3
    for a, b in zip(nets_1, nets_4):
        arr_a = a.toarray()
        arr_b = b.toarray()
        assert arr_a.shape == (100, 100)
        assert arr_b.shape == (100, 100)
        assert a.nnz > 0
        assert np.array_equal(arr_a, arr_b)


def test_serial_n_jobs_gives_identical_networks():
    df = get_test_df(n_genes=100)
    genes = list(df.index)
    # Include a duplicated edge so prior-edge multiplicities are preserved identically.
    prior = pd.DataFrame([(genes[1], genes[2]), (genes[1], genes[2]), (genes[3], genes[4])])
    opts = dict(n_nets=2, n_samp_cells=100, random_state=1, backend="serial", prior_network=prior)

    blas_before = _blas_thread_counts()
    baseline = make_networks(df, n_jobs=1, **opts)
    assert _blas_thread_counts() == blas_before
    assert len(baseline) == 2

    for n_jobs in (2, 4, -1, 0):
        actual = make_networks(df, n_jobs=n_jobs, **opts)
        assert _blas_thread_counts() == blas_before
        assert len(actual) == len(baseline)
        for ref, net in zip(baseline, actual):
            assert net.shape == ref.shape
            assert np.array_equal(net.row, ref.row)
            assert np.array_equal(net.col, ref.col)
            assert np.array_equal(net.data, ref.data)


def test_parallel_network_threshold_matches_nanquantile():
    rng = np.random.default_rng(0)
    cases = []
    for k in range(30):
        arr = rng.random((19, 32))
        if k % 3 == 0:
            # Round to create repeated values (ties) across bins.
            arr = np.round(arr, 2)
        if k % 4 == 0:
            arr[arr < 0.2] = np.nan
        if k % 5 == 0:
            arr[arr < 0.6] = 0.0
        cases.append((arr, float(rng.random())))

    for arr, q in cases:
        expected = np.nanquantile(arr, q)
        max_val = np.nanmax(arr)
        for n_blocks in (1, 2, 4):
            actual = _network_threshold(np.array_split(arr, n_blocks), max_val, q, map)
            assert np.array_equal(actual, expected, equal_nan=True)