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

import h5py
import numpy as np
import pytest

import kikuchipy as kp


class TestBrukerH5EBSD:
    def test_load(
        self, bruker_h5ebsd_file, ni_small_axes_manager, assert_dictionary_func
    ):
        # Cover grid type check
        with h5py.File(bruker_h5ebsd_file, mode="r+") as f:
            grid = f["Scan 0/EBSD/Header/Grid Type"]
            grid[()] = "hexagonal".encode()
        with pytest.raises(IOError, match="Only square grids are"):
            kp.load(bruker_h5ebsd_file)
        with h5py.File(bruker_h5ebsd_file, mode="r+") as f:
            grid = f["Scan 0/EBSD/Header/Grid Type"]
            grid[()] = "isometric".encode()

        s = kp.load(bruker_h5ebsd_file)
        assert s.data.shape == (3, 3, 60, 60)
        assert_dictionary_func(s.axes_manager.as_dictionary(), ni_small_axes_manager)

    def test_load_roi(
        self, bruker_h5ebsd_roi_file, bruker_h5ebsd_nonrectangular_roi_file
    ):
        s = kp.load(bruker_h5ebsd_roi_file)
        assert s.data.shape == (3, 2, 60, 60)

        with pytest.raises(ValueError, match="Only a rectangular region of"):
            kp.load(bruker_h5ebsd_nonrectangular_roi_file)

    def test_load_detector(self, bruker_h5ebsd_file):
        with h5py.File(bruker_h5ebsd_file, mode="r+") as f:
            header = f["Scan 0/EBSD/Header"]
            header["SampleTilt"][()] = 65.5
            header["CameraTilt"][()] = 4.2

        det = kp.load(bruker_h5ebsd_file).detector
        assert det.sample_tilt == 65.5
        assert det.tilt == 4.2

    @pytest.mark.parametrize("lazy", [False, True])
    def test_load_roi_pc_order(self, bruker_h5ebsd_roi_file, lazy):
        # Give each point in the file a unique PC and a constant pattern
        # equal to its index in the file, so that they can be compared
        with h5py.File(bruker_h5ebsd_roi_file, mode="r+") as f:
            data = f["Scan 0/EBSD/Data"]
            n = data["PCX"].size
            idx = np.arange(n)
            data["PCX"][()] = 0.1 + 0.01 * idx
            data["PCY"][()] = 0.3 + 0.01 * idx
            data["DD"][()] = 0.5 + 0.01 * idx
            data["RawPatterns"][()] = idx[:, None, None]

        s = kp.load(bruker_h5ebsd_roi_file, lazy=lazy)
        idx_map = np.asarray(s.data[..., 0, 0])

        # Map order given by IX and IY, which differs from the file order
        assert np.array_equal(idx_map, [[1, 2], [0, 3], [4, 5]])

        assert s.detector.navigation_shape == (3, 2)
        assert np.allclose(s.detector.pcx, 0.1 + 0.01 * idx_map)
        assert np.allclose(s.detector.pcy, 0.3 + 0.01 * idx_map)
        assert np.allclose(s.detector.pcz, 0.5 + 0.01 * idx_map)
