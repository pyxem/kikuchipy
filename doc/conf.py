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

# Configuration file for the Sphinx documentation app.
# See the documentation for a full list of configuration options:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

from datetime import datetime
import inspect
import os
from os.path import dirname, relpath
import re
import sys
import warnings

from numpydoc.docscrape_sphinx import SphinxDocString
import pyvista as pv

import kikuchipy as kp

# If extensions (or modules to document with autodoc) are in another
# directory, add these directories to sys.path here. If the directory
# is relative to the documentation root, use os.path.abspath to make it
# absolute, like shown here.
sys.path.append(os.path.abspath("."))
sys.path.append(".")

# Project information
project = "kikuchipy"
author = "kikuchipy developers"
copyright = f"2019-{datetime.now().year}, {author}"
release = kp.__version__

master_doc = "index"

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "matplotlib.sphinxext.plot_directive",
    "nbsphinx",
    "sphinxcontrib.bibtex",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.doctest",
    "sphinx.ext.imgconverter",
    "sphinx.ext.intersphinx",
    "sphinx.ext.linkcode",
    "sphinx.ext.mathjax",
    "numpydoc",
    "sphinx_codeautolink",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_gallery.gen_gallery",
    "sphinx_llm.txt",
]

# Create links to references within kikuchipy's documentation to these
# packages
intersphinx_mapping = {
    "bayesian-optimization": (
        "https://bayesian-optimization.github.io/BayesianOptimization/3.4.0/",
        None,
    ),
    "black": ("https://black.readthedocs.io/en/stable", None),
    "conda": ("https://docs.conda.io/projects/conda/en/latest", None),
    "coverage": ("https://coverage.readthedocs.io/en/latest", None),
    "dask": ("https://docs.dask.org/en/stable", None),
    "defdap": ("https://defdap.readthedocs.io/en/latest", None),
    "diffpy.structure": ("https://www.diffpy.org/diffpy.structure", None),
    "diffsims": ("https://diffsims.readthedocs.io/en/latest", None),
    "hyperspy": ("https://hyperspy.org/hyperspy-doc/current", None),
    "h5py": ("https://docs.h5py.org/en/stable", None),
    "imageio": ("https://imageio.readthedocs.io/en/stable", None),
    "IPython": ("https://ipython.readthedocs.io/en/stable", None),
    "ipywidgets": ("https://ipywidgets.readthedocs.io/en/stable", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
    "numba": ("https://numba.readthedocs.io/en/latest", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "nbsphinx": ("https://nbsphinx.readthedocs.io/en/latest", None),
    "nbval": ("https://nbval.readthedocs.io/en/latest", None),
    "numpydoc": ("https://numpydoc.readthedocs.io/en/latest", None),
    "orix": ("https://orix.readthedocs.io/en/stable", None),
    "packaging": ("https://packaging.python.org/en/latest", None),
    "pooch": ("https://www.fatiando.org/pooch/latest", None),
    "psygnal": ("https://psygnal.readthedocs.io/en/latest", None),
    "pyebsdindex": ("https://pyebsdindex.readthedocs.io/en/stable", None),
    "pyopencl": ("https://documen.tician.de/pyopencl", None),
    "pytest": ("https://docs.pytest.org/en/stable", None),
    "python": ("https://docs.python.org/3", None),
    "pyvista": ("https://docs.pyvista.org", None),
    "pyxem": ("https://pyxem.readthedocs.io/en/stable", None),
    "readthedocs": ("https://docs.readthedocs.com/platform/stable", None),
    "rosettasciio": ("https://rosettasciio.readthedocs.io/en/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "skimage": ("https://scikit-image.org/docs/stable", None),
    "sklearn": ("https://scikit-learn.org/stable", None),
    "sphinx": ("https://www.sphinx-doc.org/en/master", None),
    "sphinxcontrib-bibtex": (
        "https://sphinxcontrib-bibtex.readthedocs.io/en/latest",
        None,
    ),
    "sphinx-gallery": ("https://sphinx-gallery.github.io/stable", None),
    # TODO: Remove once Python >= 3.11
    "typing-extensions": ("https://typing-extensions.readthedocs.io/en/latest", None),
    "xcdskd": ("https://xcdskd.readthedocs.io/en/latest", None),
}

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files. This image also
# affects html_static_path and html_extra_path.
exclude_patterns = [
    "_build",
    "_static/logo/*.ipynb",
    # Suppress warnings from Sphinx regarding "duplicate source files":
    # https://github.com/executablebooks/MyST-NB/issues/363#issuecomment-1682540222
    "examples/*/*.ipynb",
    "examples/*/*.py",
]

# Version switcher
# ----------------
# https://pydata-sphinx-theme.readthedocs.io/en/stable/user_guide/version-dropdown.html
# All versions read the list of versions from the latest docs, so that
# the list only has to be updated in one place. Development builds
# (latest, PRs and local builds) read the list from their own source,
# so that changes to the list are visible before they are merged.
# Only the latest patch of each minor version is listed, so versions
# are matched on MAJOR.MINOR.
if "dev" in release or os.environ.get("READTHEDOCS_VERSION") == "latest":
    switcher_version_match = "dev"
    switcher_json_url = "_static/switcher.json"
else:
    switcher_version_match = ".".join(release.split(".")[:2])
    switcher_json_url = "https://kikuchipy.org/en/latest/_static/switcher.json"

# HTML theming: pydata-sphinx-theme
# https://pydata-sphinx-theme.readthedocs.io
html_theme = "pydata_sphinx_theme"
html_theme_options = {
    "github_url": "https://github.com/pyxem/kikuchipy",
    "header_links_before_dropdown": 6,
    "icon_links": [
        {
            "name": "Gitter",
            "url": "https://gitter.im/pyxem/kikuchipy",
            "icon": "fab fa-gitter",
        },
    ],
    "logo": {
        "alt_text": "kikuchipy",
        "image_dark": "_static/logo/plasma_banner_dark.png",
    },
    "navbar_end": [
        "theme-switcher",
        "version-switcher",
        "navbar-icon-links",
    ],
    "navigation_with_keys": True,
    "show_toc_level": 2,
    "show_version_warning_banner": True,
    "switcher": {
        "json_url": switcher_json_url,
        "version_match": switcher_version_match,
    },
    "use_edit_page_button": True,
}
html_context = {
    "github_user": "pyxem",
    "github_repo": "kikuchipy",
    "github_version": "develop",
    "doc_path": "doc",
}
html_static_path = ["_static"]
html_css_files = ["custom.css"]

# Logo
html_logo = "_static/logo/plasma_banner.png"
html_favicon = "_static/logo/plasma_favicon.png"

# nbsphinx
# --------
# https://nbsphinx.readthedocs.io
nbsphinx_execute = "auto"  # always, auto, never
nbsphinx_allow_errors = True
nbsphinx_execute_arguments = [
    "--InlineBackend.rc=figure.facecolor='w'",
]
# Taken from nbsphinx' own nbsphinx configuration file, with slight
# modifications to point nbviewer and Binder to the GitHub develop
# branch links when the documentation is launched from a kikuchipy
# version with "dev" in the version
if "dev" in release:
    release_version = "develop"
else:
    release_version = "v" + release
nbsphinx_prolog = (
    r"""
{% set docname = 'doc/' + env.doc2path(env.docname, base=None)[:-6] + '.ipynb' %}

.. admonition:: Live notebook

    You can run this notebook in a `live session <https://mybinder.org/v2/gh/pyxem/kikuchipy/"""
    + release_version
    + r"""?filepath={{ docname|e }}>`__ |Binder| or view it `on Github <https://github.com/pyxem/kikuchipy/blob/"""
    + release_version
    + r"""/{{ docname|e }}>`__.

.. |Binder| image:: https://static.mybinder.org/badge_logo.svg
   :target: https://mybinder.org/v2/gh/pyxem/kikuchipy/"""
    + release_version
    + r"""?filepath={{ docname|e }}
"""
)

# Whether to show all warnings when building the documentation
nitpicky = False

# sphinxcontrib-bibtex
# --------------------
# https://sphinxcontrib-bibtex.readthedocs.io
bibtex_bibfiles = ["user/bibliography.bib"]
bibtex_reference_style = "author_year"

# sphinx-codeautolink
# -------------------
codeautolink_custom_blocks = {
    "python3": None,
    "pycon3": "sphinx_codeautolink.clean_pycon",
}

# Relevant for the PDF build with LaTeX
latex_elements = {
    # pdflatex doesn't like some Unicode characters, so a replacement
    # for one of them is made here
    "preamble": r"""
    \DeclareUnicodeCharacter{2588}{-}
    \DeclareUnicodeCharacter{03BC}{u}
    """
}


def linkcode_resolve(domain, info):
    """Determine the URL corresponding to Python object.
    This is taken from SciPy's conf.py:
    https://github.com/scipy/scipy/blob/develop/doc/source/conf.py.
    """
    if domain != "py":
        return None

    modname = info["module"]
    fullname = info["fullname"]

    submod = sys.modules.get(modname)
    if submod is None:
        return None

    obj = submod
    for part in fullname.split("."):
        try:
            obj = getattr(obj, part)
        except Exception:
            return None

    try:
        fn = inspect.getsourcefile(obj)
    except Exception:
        fn = None
    if not fn:
        try:
            fn = inspect.getsourcefile(sys.modules[obj.__module__])
        except Exception:
            fn = None
    if not fn:
        return None

    try:
        source, lineno = inspect.getsourcelines(obj)
    except Exception:
        lineno = None

    if lineno:
        linespec = "#L%d-L%d" % (lineno, lineno + len(source) - 1)
    else:
        linespec = ""

    startdir = os.path.abspath(os.path.join(dirname(kp.__file__), ".."))
    fn = relpath(fn, start=startdir).replace(os.path.sep, "/")

    if fn.startswith("kikuchipy/"):
        m = re.match(r"^.*dev0\+([a-f0-9]+)$", release)
        pre_link = "https://github.com/pyxem/kikuchipy/blob/"
        if m:
            return pre_link + "%s/%s%s" % (m.group(1), fn, linespec)
        elif "dev" in release:
            return pre_link + "develop/%s%s" % (fn, linespec)
        else:
            return pre_link + "v%s/%s%s" % (release, fn, linespec)
    else:
        return None


# PyVista
# -------
# https://docs.pyvista.org
pv.global_theme.window_size = [600, 600]
# Use static display until trame works with nbsphinx:
# https://github.com/pyvista/pyvista/discussions/4809
pv.set_jupyter_backend("static")

# -- Copy button customization (taken from PyVista)
# Exclude traditional Python prompts from the copied code
copybutton_prompt_text = r">>> ?|\.\.\. "
copybutton_prompt_is_regexp = True

# sphinx.ext.autodoc
# ------------------
# https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html
autosummary_ignore_module_all = False
autosummary_imported_members = True
autodoc_typehints_format = "short"
autodoc_default_options = {
    "show-inheritance": True,
}
# Autodoc gives up resolving a function signature when one name in it is
# only imported under TYPE_CHECKING. List such names here.
autodoc_type_aliases = {
    "EBSDMasterPattern": "kikuchipy.signals.EBSDMasterPattern",
    "EBSDIndexer": "pyebsdindex.ebsd_index.EBSDIndexer",
}


def _get_kikuchipy_inherited_members() -> dict[str, list[str]]:
    """Return the public members each public class in kikuchipy's
    modules (kikuchipy.signals etc.) inherits from a kikuchipy base
    class, keyed by the class' full name.

    The class template lists these members together with the members
    defined in the class itself, while leaving out members inherited
    from other packages, like HyperSpy. Lazy signal classes are left
    out, as their non-lazy counterparts document the inherited members.
    """
    from kikuchipy.signals._kikuchipy_signal import LazyKikuchipySignal2D

    inherited = {}
    for module_name in dir(kp):
        module = getattr(kp, module_name)
        if not inspect.ismodule(module):
            continue
        for name in dir(module):
            obj = getattr(module, name)
            if (
                not inspect.isclass(obj)
                or not obj.__module__.startswith("kikuchipy")
                or issubclass(obj, LazyKikuchipySignal2D)
            ):
                continue
            members = []
            for member in dir(obj):
                if member.startswith("_") or member in obj.__dict__:
                    continue
                # The first class in the MRO defining the member
                for base in obj.__mro__[1:]:
                    if member in base.__dict__:
                        if base.__module__.startswith("kikuchipy"):
                            members.append(member)
                        break
            if members:
                inherited[f"{module.__name__}.{name}"] = members

    return inherited


# Used in custom class template
autosummary_context = {
    "kikuchipy_inherited_members": _get_kikuchipy_inherited_members()
}


# numpydoc
# --------
# https://numpydoc.readthedocs.io
numpydoc_show_class_members = False
numpydoc_use_plots = True
numpydoc_xref_param_type = True
# fmt: off
numpydoc_validation_checks = {
    "all",   # All but the following:
    "ES01",  # Not all docstrings need an extend summary
    "EX01",  # Examples: Will eventually enforce
    "GL01",  # Contradicts numpydoc examples
    "GL02",  # Appears to be broken?
    "GL07",  # Appears to be broken?
    "GL08",  # Methods can be documented in super class
    "PR01",  # Parameters can be documented in super class
    "PR02",  # Properties with setters might have docstrings w/"Returns"
    "PR04",  # Doesn't seem to work with type hints?
    "RT01",  # Abstract classes might not have return sections
    "SA01",  # Not all docstrings need a "See Also"
    "SA04",  # "See Also" section does not need descriptions
    "SS06",  # Not possible to make all summaries one line
    "YD01",  # Yields: No plan to enforce
}
# fmt: on

# matplotlib.sphinxext.plot_directive
# -----------------------------------
# https://matplotlib.org/stable/api/sphinxext_plot_directive_api.html
plot_formats = ["png"]
plot_html_show_source_link = False
plot_html_show_formats = False
plot_include_source = True


def _str_examples(self):
    examples_str = "\n".join(self["Examples"])
    if (
        self.use_plots
        and (
            re.search(r"\b(.plot)\b", examples_str)
            or re.search(r"\b(.imshow)\b", examples_str)
        )
        and "plot::" not in examples_str
    ):
        out = []
        out += self._str_header("Examples")
        out += [".. plot::", ""]
        out += self._str_indent(self["Examples"])
        out += [""]
        return out
    else:
        return self._str_section("Examples")


SphinxDocString._str_examples = _str_examples

# Sphinx-Gallery
# --------------
# https://sphinx-gallery.github.io
sphinx_gallery_conf = {
    "backreferences_dir": "reference/generated",
    "doc_module": ("kikuchipy",),
    "examples_dirs": "../examples",
    "filename_pattern": "^((?!sgskip).)*$",
    "gallery_dirs": "examples",
    "reference_url": {"kikuchipy": None},
    "run_stale_examples": False,
    "show_memory": False,  # Takes too long time
}
autosummary_generate = True

# sphinx-llm
# ----------
# https://github.com/NVIDIA/sphinx-llm#readme
# https://llmstxt.org/
llms_txt_description = (
    "kikuchipy is a library for processing, simulating and analyzing electron "
    "backscatter diffraction (EBSD) patterns in Python, built on the tools for"
    "multi-dimensional data analysis provided by the HyperSpy library."
)
llms_txt_full_build = True
# Ignoring unknown node warnings for LLM documentation build.
# TODO: Revisit when
# https://github.com/liran-funaro/sphinx-markdown-builder/issues/96 is
# fixed.
llms_txt_suppress_unknown_node_warnings = [
    "classifier",
    "PassthroughTextElement",
    "toctree",
]

# sphinx-markdown-builder
# -----------------------
# https://github.com/liran-funaro/sphinx-markdown-builder
# Dynamically built markdown files are used by sphinx-llm (no need to
# add sphinx-markdown-builder to 'extensions')
markdown_http_base = ""
markdown_anchor_signatures = True
markdown_anchor_sections = True


def custom_setup():
    """Download files used in the documentation."""
    print("[kikuchipy] Downloading example datasets (if not found in cache)")
    try:
        _ = kp.data.nickel_ebsd_large(allow_download=True)
        _ = kp.data.si_ebsd_moving_screen(0, allow_download=True)
    except () as e:
        warnings.warn(f"Download failed. Error: {e}")


custom_setup()
