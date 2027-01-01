#
# Copyright 2019-2027 the kikuchipy developers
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

import ast
from pathlib import Path

import kikuchipy

PACKAGE_DIR = Path(kikuchipy.__file__).parent
BSD_IDENTIFIER = "# SPDX-License-Identifier: BSD-3-Clause"


def get_bsd_modules() -> dict[str, Path]:
    """Return names and paths of modules with a BSD 3-Clause license."""
    modules = {}
    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        header = path.read_text(encoding="utf-8").splitlines()[:10]
        if BSD_IDENTIFIER in header:
            parts = path.relative_to(PACKAGE_DIR.parent).with_suffix("").parts
            modules[".".join(parts)] = path
    return modules


def test_bsd_modules_do_not_import_gpl_modules():
    """Modules with a BSD 3-Clause license can only import from
    kikuchipy modules with the same license.
    """
    modules = get_bsd_modules()
    assert "kikuchipy._constants" in modules

    for name, path in modules.items():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            imported = []
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, f"Use absolute imports in {name}"
                imported.append(node.module)
            for other in imported:
                if other.split(".")[0] == "kikuchipy":
                    assert other in modules, f"{name} imports from {other}"
