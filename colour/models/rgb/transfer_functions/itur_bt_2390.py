"""
Report ITU-R BT.2390-4
======================

Define the *Report ITU-R BT.2390-4* electrical-electrical transfer
function (EETF) used for the display mapping of *Perceptual Quantizer* (PQ)
signals, i.e. the *Hermite* spline tone mapping curve.

-   :func:`colour.models.eetf_BT2390`

References
----------
-   :cite:`InternationalTelecommunicationUnion2018a` : International
    Telecommunication Union. (2018). Report ITU-R BT.2390-4 - High
    dynamic range television for production and international programme
    exchange. https://www.itu.int/dms_pub/itu-r/opb/rep/\
R-REP-BT.2390-4-2018-PDF-E.pdf
"""

from __future__ import annotations

import typing

from colour.models.rgb.transfer_functions.st_2084 import (
    eotf_inverse_ST2084,
)

if typing.TYPE_CHECKING:
    from colour.hints import ArrayLike, NDArrayFloat

from colour.utilities import array_namespace, as_float, as_float_array

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "eetf_BT2390",
]


def eetf_BT2390(
    E_p: ArrayLike,
    L_B: float = 0,
    L_W: float = 10000,
    L_min: float = 0.01,
    L_max: float = 1000,
) -> NDArrayFloat:
    """
    Apply the *Report ITU-R BT.2390-4* electrical-electrical transfer
    function (EETF) to the given *Perceptual Quantizer* (PQ) encoded signal
    :math:`E'`.

    The EETF maps the signal of a mastering display with black and white
    luminances :math:`L_B` and :math:`L_W` to a target display with minimum
    and maximum luminances :math:`L_{min}` and :math:`L_{max}`: the signal is
    left untouched up to the knee starting point, rolled-off above it with a
    *Hermite* spline, and its black level is lifted using a tapering factor.

    Parameters
    ----------
    E_p
        *Perceptual Quantizer* (PQ) encoded signal :math:`E'`, e.g. the
        :math:`I`, :math:`Y'` or :math:`R'`, :math:`G'`, :math:`B'` component,
        as given by :func:`colour.models.eotf_inverse_ST2084`.
    L_B
        Mastering display black luminance :math:`L_B` in :math:`cd/m^2`. The
        recommendation suggests a value of 0 when it is not known.
    L_W
        Mastering display white luminance :math:`L_W` in :math:`cd/m^2`. The
        recommendation suggests a value of 10000 when it is not known.
    L_min
        Target display minimum luminance :math:`L_{min}` in :math:`cd/m^2`,
        including ambient.
    L_max
        Target display maximum luminance :math:`L_{max}` in :math:`cd/m^2`,
        including ambient.

    Returns
    -------
    :class:`numpy.ndarray`
        *Perceptual Quantizer* (PQ) encoded signal :math:`E_4'` for the
        target display.

    Notes
    -----
    -   *Report ITU-R BT.2390-4* defines the EETF on the range
        :math:`[0, 1]` of the normalised signal. Signal values below the
        mastering display black level or above its white level are thus
        clamped to the black and white levels before the curve is applied.
    -   When the target display peak luminance :math:`L_{max}` is greater or
        equal to the mastering display white luminance :math:`L_W`, there is
        no roll-off and only the black level lift is applied.
    -   The effective domain of the *Report ITU-R BT.2390-4* EETF is
        [0, 1] and its range is [0, 1], the *Reference* and *1* scales are
        only indicative that the data is not affected by scale
        transformations.

    +------------+-----------------------+---------------+
    | **Domain** | **Scale - Reference** | **Scale - 1** |
    +============+=======================+===============+
    | ``E_p``    | ``UN``                | ``UN``        |
    +------------+-----------------------+---------------+

    +------------+-----------------------+---------------+
    | **Range**  | **Scale - Reference** | **Scale - 1** |
    +============+=======================+===============+
    | ``E_4_p``  | ``UN``                | ``UN``        |
    +------------+-----------------------+---------------+

    References
    ----------
    :cite:`InternationalTelecommunicationUnion2018a`

    Examples
    --------
    >>> from colour.models import eotf_inverse_ST2084
    >>> eetf_BT2390(eotf_inverse_ST2084(5000), L_max=1000)  # doctest: +ELLIPSIS
    np.float64(0.7509565...)
    """

    E_p = as_float_array(E_p)

    xp = array_namespace(E_p)

    E_B = eotf_inverse_ST2084(L_B)
    E_W = eotf_inverse_ST2084(L_W)
    E_range = E_W - E_B

    # Normalisation of the signal using the mastering display black and white
    # levels, clamped to the range where the EETF is defined.
    E_1 = xp.clip((E_p - E_B) / E_range, min=0, max=1)

    # Black and white levels of the target display, normalised using the
    # mastering display black and white levels.
    min_Lum = (eotf_inverse_ST2084(L_min) - E_B) / E_range
    max_Lum = (eotf_inverse_ST2084(L_max) - E_B) / E_range

    K_S = 1.5 * max_Lum - 0.5
    b = min_Lum

    # 1:1 mapping below the knee starting point and *Hermite* spline above.
    if K_S < 1:
        T = (E_1 - K_S) / (1 - K_S)
        T_2 = T * T
        T_3 = T_2 * T

        P = (
            (2 * T_3 - 3 * T_2 + 1) * K_S
            + (T_3 - 2 * T_2 + T) * (1 - K_S)
            + (-2 * T_3 + 3 * T_2) * max_Lum
        )

        E_2 = xp.where(E_1 < K_S, E_1, P)
    else:
        E_2 = E_1

    # Black level lift with tapering factor.
    E_3 = E_2 + b * (1 - E_2) ** 4

    # Inverse of the normalisation.
    E_4_p = E_3 * E_range + E_B

    return as_float(E_4_p)
