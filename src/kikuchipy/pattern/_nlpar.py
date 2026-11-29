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

import numpy as np
import scipy.optimize as opt

from kikuchipy.pattern.chunk import _rescale_neighbour_averaged_patterns

_logger = logging.getLogger(__name__)

# PyEBSDIndex' NLPAR kernel is a parallel Numba function. Numba's
# default threading layer ("workqueue") aborts the Python process if
# such a function is called from more than one thread at a time, which
# happens when Dask computes chunks in parallel threads. Calls are
# therefore serialized with this lock. The kernel itself runs in
# parallel over patterns.
_NLPAR_LOCK = threading.Lock()


def _estimate_sigma_nlpar(patterns: np.ndarray, signal_mask: np.ndarray) -> np.ndarray:
    """Estimate patterns' standard deviation (sigma) of the noise.

    See docstring of
    :meth:`~kikuchipy.signals.EBSD.average_non_local_neighbour_patterns`.

    Parameters
    ----------
    patterns
        EBSD patterns.
    signal_mask
        A boolean mask of detector pixels to consider in the
        calculations. (equal to ``False``, i.e. pixels to *mask
        out* are ``True``.) The mask must be equal to the signal's
        signal shape. If not given all pixels are used.

    Returns
    -------
    sigma
        Patterns' standard deviation (of the noise).

    Notes
    -----
    Requires PyEBSDIndex.
    """
    from pyebsdindex.nlpar_cpu import NLPAR

    pats = np.asarray(patterns, dtype=np.float32)

    ndim = np.ndim(pats)
    if ndim == 3:
        nrows, ncols = pats.shape[0], 1
    else:
        nrows, ncols = pats.shape[:2]
    h, w = pats.shape[-2:]
    npix = h * w

    if signal_mask is not None:
        if signal_mask.shape != (h, w):
            raise ValueError("The shape of 'signal_mask' must match the signal shape.")
    elif signal_mask is None:
        signal_mask = np.zeros((h, w), dtype=bool)

    indices = np.arange(npix)[np.flatnonzero(~signal_mask)]

    # Line 754: sigma, corr. accumulated squared difference, and
    # norm. distances for lamda opt.:
    sigma, *_ = NLPAR.sigma_numba(
        pats.reshape((nrows * ncols,) + (-1,)).copy(),
        nn=1,  # search_radius
        nrows=nrows,
        ncols=ncols,
        rowstartcount=np.asarray((0, nrows)),
        colstartcount=np.asarray((0, ncols)),
        indices=indices,
        saturation_protect=True,
    )

    return sigma.astype(np.float32)


def _optimise_lambda(
    patterns: np.ndarray,
    search_radius: int = 1,
    dthresh: float = 0.0,
    signal_mask: np.ndarray | None = None,
    target_weights: tuple | list = (0.5, 0.34, 0.25),
) -> np.ndarray:
    """This function is essentially the same as
    :func:`pyebsdindex.nlpar_cpu.opt_lambda_cpu`, but slightly modified
    to enable optimization of lambda through
    :func:`_average_non_local_neighbour_patterns`.

    Parameters
    ----------
    patterns
        EBSD patterns.
    search_radius
        Pattern nearest neighbour search radius.
    dthresh
        Distance threshold used during NLPAR weighting to
        suppress neighbours that are too dissimilar.
    signal_mask
        A boolean mask of detector pixels to consider in the
        calculations. (equal to ``False``, i.e. pixels to *mask
        out* are ``True``.) The mask must be equal to the signal's
        signal shape. If not given all pixels are used.'
    target_weights
        Target average weights (over all points in the EBSD scan)
        that corresponds to an optimised lambda.

    Returns
    -------
    lamopt_values
        Array of optimised lamda corresponding to the target weights.

    Notes
    -----
    Requires PyEBSDIndex.
    """
    # C.f. line 94:
    # will accept all keywords to calcsigma_cpu.
    # See NLPAR __init__ for default values
    from pyebsdindex.nlpar_cpu import NLPAR

    patterns = np.asarray(patterns, dtype=np.float32)

    ny, nx, sy, sx = patterns.shape

    target_weights = np.asarray(target_weights)
    dthresh = np.float64(dthresh)

    def loptfunc(lam, d2, tw, dthresh):
        temp = np.maximum(d2, dthresh)
        dw = np.exp(-(temp) / lam**2)
        w = np.sum(dw, axis=2) + 1e-12
        metric = np.mean(np.abs(tw - 1.0 / w))
        return metric

    ncols = np.uint64(nx)
    nrows = np.uint64(ny)

    nn = search_radius
    nn = np.uint64(nn)

    if signal_mask is None:
        signal_mask = np.zeros((sy, sx), bool)

    indices = np.arange(sy * sx)[np.flatnonzero(~signal_mask)]

    # C.f. lines 266 & 486:
    # https://github.com/USNavalResearchLaboratory/PyEBSDIndex/blob/main/pyebsdindex/nlpar_cpu.py
    sigma, d2, _ = NLPAR.sigma_numba(
        patterns.reshape((ny * nx, sy * sx)).copy(),
        nn=search_radius,
        nrows=nrows,
        ncols=ncols,
        rowstartcount=np.asarray((0, ny)),
        colstartcount=np.asarray((0, nx)),
        indices=indices,
    )

    lamopt_values = []
    stride = (
        1 if sigma.size < 1e6 else 2
    )  # for large scans cut down on the optimization time.
    for tw in target_weights:
        lam = 1.0
        lambopt1 = opt.minimize(
            loptfunc,
            lam,
            args=(d2[0::stride, 0::stride, :], tw, dthresh),
            method="Nelder-Mead",
            bounds=[[0.001, 10.0]],
            options={"fatol": 0.0001},
        )

        lamopt_values.append(lambopt1["x"])

    lamopt_values = np.asarray(lamopt_values)

    _logger.info(
        f"With target weights: {target_weights}\n"
        f"The optimized lambda values are: {lamopt_values.flatten()}\n"
        f"Optimal choice (median): {np.median(lamopt_values)}"
    )

    return lamopt_values.flatten()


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
