#
# Copyright 2019-2027 the kikuchipy developers
#
# SPDX-License-Identifier: BSD-3-Clause
#

"""Creation of a small EBSD master pattern simulation using ebsdsim for
testing and IO documentation.
"""

from pathlib import Path

import ebsdsim as es


def create_small_ebsdsim_npz_file(path: Path) -> None:
    mp = es.master_pattern_from_cif(
        "Ni.cif",
        halfw=10,
        voltage_kv=20.0,
        sigma_deg=70.0,
        energy_binwidth_keV=10.0,
        level="fast",
    )
    es.save_master_pattern(mp, path)
