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

"""
===========================
Neighbour pattern averaging
===========================

This example shows how to average each pattern in a scan with its nearest neighbours.
Two methods are available:

- static window weights with :meth:`~kikuchipy.signals.EBSD.average_neighbour_patterns`:
  same weights applied to averaging of each pattern to their neighbors, typically in a
  (3 x 3) window, say

  .. code::

    0 1 0
    1 1 1
    0 1 0

- dynamic window weights with
  :meth:`~kikuchipy.signals.EBSD.average_non_local_neighbour_patterns`: weights are
  based on how similar each pattern is to their neighbors, typically in a wider window,
  say (7 x 7).
  This method calls the socalled Non-Local Pattern Averaging and Re-indexing (NLPAR)
  implementation in :mod:`pyebsdindex` described in :cite:`brewick2019nlpar`.

More details are given in the
:doc:`pattern processing tutorial </tutorials/pattern_processing>` and the
:doc:`feature maps tutorial </tutorials/feature_maps>`.
"""

# %%
import hyperspy.api as hs
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

import kikuchipy as kp

# Silence progressbars
hs.preferences.General.show_progressbar = False

# %%
# Load Ni patterns and subtract static and dynamic background.
s = kp.data.nickel_ebsd_large()
print(s)

s.remove_static_background()
s.remove_dynamic_background()

# %%
# Get image quality before averaging
iq1 = s.get_image_quality()

# %%
# Keep one pattern for comparison.
x, y = (45, 48)
pattern1 = s.inav[x, y].deepcopy()

# %%
# Average in a (3, 3) window with a Gaussian kernel with a standard deviation of 1.
s2 = s.average_neighbour_patterns(window="gaussian", std=1, inplace=False)

iq2 = s2.get_image_quality()
pattern2 = s2.inav[x, y]

# %%
# .. note::
#
#   Non-local (NL) averaging requires :mod:`pyebsdindex`.
#
# Average in a (7, 7) window with varying weights.
s3 = s.average_non_local_neighbour_patterns(inplace=False)

iq3 = s3.get_image_quality()
pattern3 = s3.inav[x, y]

# %%
# Gather everything
titles = [
    "Static + Dynamic",
    "Static + Dynamic + Averaging",
    "Static + Dynamic + NL averaging",
]
patterns = [pattern1, pattern2, pattern3]
iqs = [iq1, iq2, iq3]

# %%
# Plot pattern and histograms of image qualities before and after averaging.
fig, axes = plt.subplots(
    2, 3, height_ratios=[3, 1.5], layout="constrained", figsize=(10, 5)
)
for ax, pattern, title in zip(axes[0], patterns, titles):
    ax.imshow(pattern, cmap="gray")
    ax.set_title(title)
    ax.axis("off")
for ax, iq in zip(axes[1], iqs):
    ax.hist(iq.ravel(), bins=100)
    ax.set(xlabel="IQ all patterns", ylabel="Frequency")

# %%
# Notice how the worst IQ is lower after NL averaging than regular averaging, while the
# highest IQ is higher for the former compared to the latter.
#
# Let's plot the three IQ maps applying the same colorbar range and highlighting the
# pattern plotted above.
norm = mcolors.Normalize(vmin=np.min(iqs), vmax=np.max(iqs))
fig2, axes2 = plt.subplots(ncols=3, figsize=(10, 3), layout="constrained")
images = []
for ax, iq, title in zip(axes2, iqs, titles):
    images.append(ax.imshow(iq, norm=norm))
    ax.scatter(x, y, c="w", ec="k")
    ax.set_title(title)
    ax.axis("off")
fig2.colorbar(
    images[0], ax=axes2[2], orientation="vertical", label="Image quality", shrink=0.75
)
