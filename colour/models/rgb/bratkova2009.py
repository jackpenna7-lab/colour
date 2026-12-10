"""
oRGB Colourspace
================

Define the :math:`oRGB` colourspace encoding and decoding transformations. The
:math:`oRGB` colourspace is a simple opponent colour space derived from
non-linear :math:`R'G'B'` values: a luma channel :math:`L'` and two chroma
channels :math:`C'_{yb}` (yellow-blue) and :math:`C'_{rg}` (red-green) forming
true *Hering* opponent axes.

-   :func:`colour.RGB_to_oRGB`
-   :func:`colour.oRGB_to_RGB`

References
----------
-   :cite:`Bratkova2009` : Bratkova, M., Boulos, S., & Shirley, P. (2009).
    oRGB: A Practical Opponent Color Space for Computer Graphics. IEEE
    Computer Graphics and Applications, 29(1), 42-55.
    doi:10.1109/MCG.2009.13
"""

from __future__ import annotations

import numpy as np

from colour.algebra import vecmul
from colour.hints import (  # noqa: TC001
    Domain1,
    NDArrayFloat,
    Range1,
)
from colour.utilities import array_namespace, from_range_1, to_domain_1, tsplit, tstack

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "RGB_to_oRGB",
    "oRGB_to_RGB",
]

MATRIX_RGB_TO_LC_1C_2: NDArrayFloat = np.array(
    [
        [0.299, 0.587, 0.114],
        [0.5, 0.5, -1.0],
        [0.866, -0.866, 0.0],
    ]
)
"""*RGB* colourspace to *L'C'_1C'_2* colourspace matrix."""

MATRIX_LC_1C_2_TO_RGB: NDArrayFloat = np.linalg.inv(MATRIX_RGB_TO_LC_1C_2)
"""*L'C'_1C'_2* colourspace to *RGB* colourspace matrix."""


def RGB_to_oRGB(RGB: Domain1) -> Range1:
    """
    Convert from *RGB* colourspace to *oRGB* colourspace.

    Parameters
    ----------
    RGB
       Non-linear *RGB* colourspace array, i.e. :math:`R'G'B'`.

    Returns
    -------
    :class:`numpy.ndarray`
        *oRGB* colourspace array :math:`L'C'_{yb}C'_{rg}`.

    Notes
    -----
    +------------+-----------------------+---------------+
    | **Domain** | **Scale - Reference** | **Scale - 1** |
    +============+=======================+===============+
    | ``RGB``    | 1                     | 1             |
    +------------+-----------------------+---------------+

    +---------------+-----------------------+---------------+
    | **Range**     | **Scale - Reference** | **Scale - 1** |
    +===============+=======================+===============+
    | ``LC_ybC_rg`` | 1                     | 1             |
    +---------------+-----------------------+---------------+

    -   The *oRGB* colourspace is defined from non-linear :math:`R'G'B'`
        values, it is not a colourspace relative to the CIE XYZ tristimulus
        values.
    -   Positive :math:`C'_{yb}` is yellow and negative :math:`C'_{yb}` is
        blue, positive :math:`C'_{rg}` is red and negative :math:`C'_{rg}` is
        green.

    References
    ----------
    :cite:`Bratkova2009`

    Examples
    --------
    >>> RGB = np.array([0.45620519, 0.03081071, 0.04091952])
    >>> RGB_to_oRGB(RGB)  # doctest: +ELLIPSIS
    array([ 0.1591560..., -0.0065620...,  0.4203705...])
    """

    RGB = to_domain_1(RGB)

    xp = array_namespace(RGB)

    L, C_1, C_2 = tsplit(vecmul(MATRIX_RGB_TO_LC_1C_2, RGB))

    # Angle in the linear chroma plane and its non-uniform scaling, the
    # transformation is symmetric around the yellow-blue axis.
    theta = xp.atan2(C_2, C_1)
    theta_a = xp.abs(theta)
    theta_o = xp.sign(theta) * xp.where(
        theta_a < xp.pi / 3,
        (3 / 2) * theta_a,
        xp.pi / 2 + (3 / 4) * (theta_a - xp.pi / 3),
    )

    # Rotation of the chroma plane.
    delta = theta_o - theta
    cos_d = xp.cos(delta)
    sin_d = xp.sin(delta)

    C_yb = cos_d * C_1 - sin_d * C_2
    C_rg = sin_d * C_1 + cos_d * C_2

    LC_ybC_rg = tstack([L, C_yb, C_rg])

    return from_range_1(LC_ybC_rg)


def oRGB_to_RGB(LC_ybC_rg: Domain1) -> Range1:
    """
    Convert from *oRGB* colourspace to *RGB* colourspace.

    Parameters
    ----------
    LC_ybC_rg
        *oRGB* colourspace array :math:`L'C'_{yb}C'_{rg}`.

    Returns
    -------
    :class:`numpy.ndarray`
        Non-linear *RGB* colourspace array, i.e. :math:`R'G'B'`.

    Notes
    -----
    +---------------+-----------------------+---------------+
    | **Domain**    | **Scale - Reference** | **Scale - 1** |
    +===============+=======================+===============+
    | ``LC_ybC_rg`` | 1                     | 1             |
    +---------------+-----------------------+---------------+

    +------------+-----------------------+---------------+
    | **Range**  | **Scale - Reference** | **Scale - 1** |
    +============+=======================+===============+
    | ``RGB``    | 1                     | 1             |
    +------------+-----------------------+---------------+

    References
    ----------
    :cite:`Bratkova2009`

    Examples
    --------
    >>> LC_ybC_rg = np.array([0.15915606, -0.00656202, 0.42037055])
    >>> oRGB_to_RGB(LC_ybC_rg)  # doctest: +ELLIPSIS
    array([0.4562051..., 0.0308107..., 0.0409195...])
    """

    LC_ybC_rg = to_domain_1(LC_ybC_rg)

    xp = array_namespace(LC_ybC_rg)

    L, C_yb, C_rg = tsplit(LC_ybC_rg)

    # Angle in the oRGB chroma plane and its inverse non-uniform scaling.
    theta_o = xp.atan2(C_rg, C_yb)
    theta_o_a = xp.abs(theta_o)
    theta = xp.sign(theta_o) * xp.where(
        theta_o_a < xp.pi / 2,
        (2 / 3) * theta_o_a,
        xp.pi / 3 + (4 / 3) * (theta_o_a - xp.pi / 2),
    )

    # Rotation of the chroma plane.
    delta = theta - theta_o
    cos_d = xp.cos(delta)
    sin_d = xp.sin(delta)

    C_1 = cos_d * C_yb - sin_d * C_rg
    C_2 = sin_d * C_yb + cos_d * C_rg

    RGB = vecmul(MATRIX_LC_1C_2_TO_RGB, tstack([L, C_1, C_2]))

    return from_range_1(RGB)
