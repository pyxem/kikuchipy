#
# Copyright 2019-2026 the kikuchipy developers
#
# This file is part of kikuchipy.
#
# kikuchipy is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# kikuchipy is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with kikuchipy. If not, see <http://www.gnu.org/licenses/>.
#

import logging
import threading

import dask.array as da
import numpy as np
import scipy.optimize as opt

from kikuchipy.pattern.chunk import _rescale_neighbour_averaged_patterns

_logger = logging.getLogger(__name__)

# PyEBSDIndex' NLPAR kernels (sigma estimation and averaging) are
# parallel Numba functions. Numba's default threading layer
# ("workqueue") aborts the Python process if such functions are called
# from more than one thread at a time, which happens when Dask computes
# chunks in parallel threads. Calls are therefore serialized with this
# lock. The kernels themselves run in parallel over patterns.
_NLPAR_LOCK = threading.Lock()

# Nearest neighbour search radius used by PyEBSDIndex when estimating
# sigma and optimizing lambda
_SIGMA_SEARCH_RADIUS = 1


def _estimate_sigma_and_distances(
    patterns: da.Array,
    signal_mask: np.ndarray,
    saturation_protect: bool = True,
) -> da.Array:
    """Return a lazy estimate of the patterns' standard deviation
    (sigma) of the noise and of the normalized distances to their
    nearest neighbours, using PyEBSDIndex' NLPAR implementation.

    The estimate of sigma for a pattern is based on the smallest
    distance to its nearest neighbours. The normalized distances are
    used to optimize the averaging parameter lambda.

    Parameters
    ----------
    patterns
        Patterns of shape (n rows, n columns, height, width), with
        only one chunk in the signal dimensions.
    signal_mask
        Boolean mask of shape (height, width), where pixels equal to
        True are not used in the calculations.
    saturation_protect
        Whether to exclude pixels with an intensity of at least 99.61%
        of the maximum intensity of all patterns. Default is True. If
        True, the maximum intensity is computed immediately.

    Returns
    -------
    sigma_and_distances
        Array of shape (n rows, n columns, 10). The first element along
        the last axis is sigma, while the remaining nine are the
        normalized distances to the pattern itself and its nearest
        neighbours.

    Notes
    -----
    Requires PyEBSDIndex. The result is independent of chunking.
    """
    # The normalized distances of a pattern depend on the sigma of its
    # neighbours, which depend on the neighbours' neighbours
    depth = 2 * _SIGMA_SEARCH_RADIUS

    # Compute the maximum before building the graph: Having it in the
    # graph forces Dask to keep all patterns in memory until it is known
    if saturation_protect:
        data_max = np.float32(patterns.max().compute())
    else:
        data_max = np.float32(0)

    overlapped = da.overlap.overlap(
        patterns, depth={0: depth, 1: depth, 2: 0, 3: 0}, boundary="none"
    )
    n_values = 1 + (2 * _SIGMA_SEARCH_RADIUS + 1) ** 2
    sigma_and_distances = da.map_blocks(
        _estimate_sigma_and_distances_chunk,
        overlapped,
        data_max=data_max,
        indices=np.flatnonzero(~signal_mask).astype(np.int64),
        saturation_protect=saturation_protect,
        drop_axis=(2, 3),
        new_axis=2,
        chunks=overlapped.chunks[:2] + ((n_values,),),
        dtype=np.float32,
    )
    sigma_and_distances = da.overlap.trim_internal(
        sigma_and_distances, {0: depth, 1: depth, 2: 0}, boundary="none"
    )

    return sigma_and_distances


def _estimate_sigma_and_distances_chunk(
    patterns: np.ndarray,
    data_max: np.float32,
    indices: np.ndarray,
    saturation_protect: bool,
) -> np.ndarray:
    """Estimate sigma and normalized distances for a chunk of patterns.

    See :func:`_estimate_sigma_and_distances` for details.
    """
    from pyebsdindex.nlpar_cpu import NLPAR

    nrows, ncols, h, w = patterns.shape
    n_patterns = nrows * ncols

    # PyEBSDIndex excludes saturated pixels based on the maximum
    # intensity of the patterns passed in. To make the result
    # independent of chunking, an extra pattern with the maximum
    # intensity of all patterns is appended. Only the first
    # nrows * ncols patterns are used otherwise.
    data = np.empty((n_patterns + 1, h * w), dtype=np.float32)
    data[:n_patterns] = patterns.reshape(n_patterns, h * w)
    data[n_patterns] = data_max

    with _NLPAR_LOCK:
        sigma, distances, _ = NLPAR.sigma_numba(
            data,
            nn=np.int64(_SIGMA_SEARCH_RADIUS),
            nrows=np.int64(nrows),
            ncols=np.int64(ncols),
            rowstartcount=np.array([0, nrows], dtype=np.int64),
            colstartcount=np.array([0, ncols], dtype=np.int64),
            indices=indices,
            saturation_protect=saturation_protect,
        )

    return np.concatenate([sigma[..., None], distances], axis=-1)


def _optimise_lambda(
    distances: np.ndarray,
    dthresh: float = 0.0,
    target_weights: tuple | list = (0.5, 0.34, 0.25),
) -> np.ndarray:
    """Return values of the averaging parameter lambda giving the
    target average weights of the center pattern.

    This is the optimization in
    :meth:`pyebsdindex.nlpar_cpu.NLPAR.opt_lambda_cpu`, without the
    reading of patterns from file.

    Parameters
    ----------
    distances
        Normalized distances of each pattern to the pattern itself and
        its nearest neighbours of shape (n rows, n columns, 9), as
        returned from :func:`_estimate_sigma_and_distances`.
    dthresh
        Distance threshold used during NLPAR weighting to suppress
        neighbours that are too dissimilar.
    target_weights
        Target average weights (over all patterns) of the center
        pattern, each giving one optimized lambda.

    Returns
    -------
    lamopt_values
        Optimized lambda for each target weight.
    """
    target_weights = np.asarray(target_weights)
    dthresh = np.float64(dthresh)

    def loptfunc(lam, d2, tw, dthresh):
        temp = np.maximum(d2, dthresh)
        dw = np.exp(-(temp) / lam**2)
        w = np.sum(dw, axis=2) + 1e-12
        metric = np.mean(np.abs(tw - 1.0 / w))
        return metric

    # For large scans, cut down on the optimization time
    n_patterns = distances.shape[0] * distances.shape[1]
    stride = 1 if n_patterns < 1e6 else 2

    lamopt_values = []
    for tw in target_weights:
        lambopt1 = opt.minimize(
            loptfunc,
            1.0,
            args=(distances[0::stride, 0::stride, :], tw, dthresh),
            method="Nelder-Mead",
            bounds=[[0.001, 10.0]],
            options={"fatol": 0.0001},
        )
        lamopt_values.append(lambopt1["x"])

    lamopt_values = np.asarray(lamopt_values).flatten()

    _logger.info(
        f"With target weights: {target_weights}\n"
        f"The optimized lambda values are: {lamopt_values}\n"
        f"Optimal choice (median): {np.median(lamopt_values)}"
    )

    return lamopt_values


def _average_non_local_neighbour_patterns(
    patterns: np.ndarray,
    sigma: np.ndarray,
    lamda: float,
    search_radius: int,
    signal_mask: np.ndarray,
    dtype_out: np.dtype,
    omin: int | float,
    omax: int | float,
) -> np.ndarray:
    """Average non-local patterns in a chunk using PyEBSDIndex' NLPAR
    implementation and rescale the averaged patterns.

    See docstring of the using EBSD method.

    Parameters
    ----------
    patterns
        Patterns of shape (n rows, n columns, height, width).
    sigma
        Standard deviation of the noise of shape (n rows, n columns, 1,
        1).
    lamda
        Parameter controlling the averaging weight decay.
    search_radius
        Search radius in number of patterns.
    signal_mask
        Boolean mask of shape (height, width), where pixels equal to
        True are not used in the distance calculations, and are not
        averaged.
    dtype_out
        Data type of the rescaled patterns.
    omin, omax
        Intensity range of the rescaled patterns.

    Returns
    -------
    rescaled_patterns
        Averaged and rescaled patterns.

    Notes
    -----
    Requires PyEBSDIndex. Both dimensions of the chunk must be at least
    as large as the search window (2 * search radius + 1).
    """
    from pyebsdindex.nlpar_cpu import NLPAR

    nrows, ncols, h, w = patterns.shape

    data = np.ascontiguousarray(
        patterns.reshape(nrows * ncols, h * w), dtype=np.float32
    )
    indices = np.flatnonzero(~signal_mask).astype(np.int64)

    with _NLPAR_LOCK:
        averaged = NLPAR.nlpar_nb(
            data=data,
            lam=np.float32(lamda),
            sr=np.int64(search_radius),
            dthresh=np.float32(0),
            sigma=np.ascontiguousarray(sigma.reshape(nrows, ncols), dtype=np.float32),
            nrows=np.int64(nrows),
            ncols=np.int64(ncols),
            # Always pass a new array: The kernel modifies it in-place
            calclim=np.array([0, 0, ncols, nrows], dtype=np.int64),
            indices_in=indices,
            saturation_protect=False,
            diff_offset=np.float32(0),
        )
    averaged = averaged.reshape(patterns.shape)

    # Keep masked-out pixels as they were
    averaged[..., signal_mask] = patterns[..., signal_mask]

    rescaled_patterns = _rescale_neighbour_averaged_patterns(
        patterns=averaged,
        window_sums=np.ones((nrows, ncols)),
        dtype_out=dtype_out,
        omin=omin,
        omax=omax,
    )

    return rescaled_patterns
