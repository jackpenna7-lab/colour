"""
Define the unit tests for the
:mod:`colour.models.rgb.transfer_functions.itur_bt_2390` module.
"""

from __future__ import annotations

import typing

import numpy as np

from colour.constants import TOLERANCE_ABSOLUTE_TESTS
from colour.models.rgb.transfer_functions import eetf_BT2390, eotf_inverse_ST2084
from colour.utilities import (
    as_ndarray,
    domain_range_scale,
    ignore_numpy_errors,
    xp_as_array,
    xp_assert_close,
    xp_reshape,
)

if typing.TYPE_CHECKING:
    from colour.hints import ModuleType

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "TestEetf_BT2390",
]


class TestEetf_BT2390:
    """
    Define :func:`colour.models.rgb.transfer_functions.itur_bt_2390.\
eetf_BT2390` definition unit tests methods.
    """

    def test_eetf_BT2390(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2390.\
eetf_BT2390` definition.
        """

        # Mastering display: 0 - 10000 cd/m^2, target display: 0.01 - 1000
        # cd/m^2 (*Report ITU-R BT.2390-4* Figure 18 example).
        for L, E_4_p in (
            (0, 0.02148621379868528),
            (0.01, 0.041183853210849726),
            (1, 0.1611641857137252),
            (100, 0.509336564159934),
            (1000, 0.715202370233386),
            (2000, 0.739563093145155),
            (5000, 0.7509565749573889),
            (10000, 0.7519085974157802),
        ):
            xp_assert_close(
                eetf_BT2390(xp_as_array(eotf_inverse_ST2084(L), xp=xp)),
                E_4_p,
                atol=TOLERANCE_ABSOLUTE_TESTS,
            )

        # Mastering display: 0.005 - 4000 cd/m^2, target display: 0.1 - 600
        # cd/m^2.
        for L, E_4_p in (
            (0.005, 0.06233686566269587),
            (0.1, 0.10030651292128129),
            (100, 0.5099234109539028),
            (600, 0.6659740200199814),
            (1000, 0.6845400817320575),
            (4000, 0.6964320118358989),
        ):
            xp_assert_close(
                eetf_BT2390(
                    xp_as_array(eotf_inverse_ST2084(L), xp=xp),
                    0.005,
                    4000,
                    0.1,
                    600,
                ),
                E_4_p,
                atol=TOLERANCE_ABSOLUTE_TESTS,
            )

    def test_eetf_BT2390_properties(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2390.\
eetf_BT2390` definition properties.
        """

        L_B, L_W, L_min, L_max = 0.0, 10000.0, 0.0, 1000.0

        E_B = eotf_inverse_ST2084(L_B)
        E_W = eotf_inverse_ST2084(L_W)
        E_p = np.linspace(E_B, E_W, 1001)
        E_4_p = as_ndarray(eetf_BT2390(xp_as_array(E_p, xp=xp), L_B, L_W, L_min, L_max))

        # The curve is monotonically non-decreasing.
        assert np.all(np.diff(E_4_p) >= 0)

        # The peak of the mastering display is mapped to the peak of the
        # target display.
        xp_assert_close(
            E_4_p[-1],
            eotf_inverse_ST2084(L_max),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # Below the knee starting point the mapping is 1:1 when there is no
        # black level lift.
        E_L_max = eotf_inverse_ST2084(L_max)
        K_S = 1.5 * (E_L_max - E_B) / (E_W - E_B) - 0.5
        below = E_p < E_B + K_S * (E_W - E_B)
        xp_assert_close(
            E_4_p[below],
            E_p[below],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # The target display black level is reached at the mastering display
        # black level.
        xp_assert_close(
            eetf_BT2390(xp_as_array(E_B, xp=xp), 0, 10000, 0.05, 1000),
            eotf_inverse_ST2084(0.05),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # A target display at least as bright as the mastering display only
        # applies the black level lift, there is no roll-off.
        xp_assert_close(
            eetf_BT2390(xp_as_array(E_p, xp=xp), L_B, 1000, L_min, 4000),
            np.clip(E_p, E_B, eotf_inverse_ST2084(1000)),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # Signal values outside the mastering display range are clamped.
        xp_assert_close(
            eetf_BT2390(xp_as_array([-1.0, 2.0], xp=xp), L_B, L_W, L_min, L_max),
            [E_4_p[0], E_4_p[-1]],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_eetf_BT2390(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2390.\
eetf_BT2390` definition n-dimensional arrays support.
        """

        E_p = 0.508078421517399
        E_4_p = as_ndarray(eetf_BT2390(xp_as_array(E_p, xp=xp)))

        E_p = xp.tile(xp_as_array(E_p, xp=xp), (6,))
        E_4_p = xp.tile(xp_as_array(E_4_p, xp=xp), (6,))
        xp_assert_close(eetf_BT2390(E_p), E_4_p, atol=TOLERANCE_ABSOLUTE_TESTS)

        E_p = xp_reshape(xp_as_array(E_p, xp=xp), (2, 3), xp=xp)
        E_4_p = xp_reshape(xp_as_array(E_4_p, xp=xp), (2, 3), xp=xp)
        xp_assert_close(eetf_BT2390(E_p), E_4_p, atol=TOLERANCE_ABSOLUTE_TESTS)

        E_p = xp_reshape(xp_as_array(E_p, xp=xp), (2, 3, 1), xp=xp)
        E_4_p = xp_reshape(xp_as_array(E_4_p, xp=xp), (2, 3, 1), xp=xp)
        xp_assert_close(eetf_BT2390(E_p), E_4_p, atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_domain_range_scale_eetf_BT2390(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2390.\
eetf_BT2390` definition domain and range scale support.
        """

        E_p = 0.508078421517399
        E_4_p = as_ndarray(eetf_BT2390(xp_as_array(E_p, xp=xp)))

        d_r = (("reference", 1), ("1", 1), ("100", 1))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    eetf_BT2390(xp_as_array(E_p * factor, xp=xp)),
                    E_4_p * factor,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_eetf_BT2390(self) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2390.\
eetf_BT2390` definition nan support.
        """

        eetf_BT2390(np.array([-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]))
