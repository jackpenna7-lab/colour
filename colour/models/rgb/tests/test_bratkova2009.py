"""Defines unit tests for :mod:`colour.models.rgb.bratkova2009` module."""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    from colour.hints import ModuleType

from itertools import product

import numpy as np

from colour.constants import TOLERANCE_ABSOLUTE_TESTS
from colour.models.rgb import RGB_to_oRGB, oRGB_to_RGB
from colour.utilities import (
    as_ndarray,
    domain_range_scale,
    ignore_numpy_errors,
    xp_as_array,
    xp_assert_close,
    xp_reshape,
)

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "TestRGB_to_oRGB",
    "TestoRGB_to_RGB",
]


class TestRGB_to_oRGB:
    """
    Define :func:`colour.models.rgb.bratkova2009.RGB_to_oRGB` definition unit
    tests methods.
    """

    def test_RGB_to_oRGB(self, xp: ModuleType) -> None:
        """Test :func:`colour.models.rgb.bratkova2009.RGB_to_oRGB` definition."""

        xp_assert_close(
            RGB_to_oRGB(xp_as_array([0.45620519, 0.03081071, 0.04091952], xp=xp)),
            [0.15915606, -0.00656202, 0.42037055],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            RGB_to_oRGB(xp_as_array([0.2, 0.6, 0.9], xp=xp)),
            [0.5146, -0.54654380, -0.26698846],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            RGB_to_oRGB(xp_as_array([0.0, 0.0, 0.0], xp=xp)),
            [0.0, 0.0, 0.0],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            RGB_to_oRGB(xp_as_array([1.0, 1.0, 1.0], xp=xp)),
            [1.0, 0.0, 0.0],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_RGB_to_oRGB_opponent_axes(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.bratkova2009.RGB_to_oRGB` definition
        opponent axes, i.e. yellow is opposite blue and red is opposite green.
        """

        # Yellow and blue are on the yellow-blue axis, with opposite signs.
        xp_assert_close(
            RGB_to_oRGB(xp_as_array([1.0, 1.0, 0.0], xp=xp)),
            [0.886, 1.0, 0.0],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            RGB_to_oRGB(xp_as_array([0.0, 0.0, 1.0], xp=xp)),
            [0.114, -1.0, 0.0],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # Red and green are on the red-green axis, with opposite signs.
        xp_assert_close(
            RGB_to_oRGB(xp_as_array([1.0, 0.0, 0.0], xp=xp)),
            [0.299, 0.0, 1.0],
            atol=1e-4,
        )

        xp_assert_close(
            RGB_to_oRGB(xp_as_array([0.0, 1.0, 0.0], xp=xp)),
            [0.587, 0.0, -1.0],
            atol=1e-4,
        )

        # Achromatic colours have no chroma.
        grey = np.linspace(0, 1, 11)
        xp_assert_close(
            RGB_to_oRGB(xp_as_array(np.tile(grey[..., None], 3), xp=xp))[..., 1:],
            np.zeros((11, 2)),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_RGB_to_oRGB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.bratkova2009.RGB_to_oRGB` definition
        n-dimensional arrays support.
        """

        RGB = xp_as_array([0.45620519, 0.03081071, 0.04091952], xp=xp)
        LC_ybC_rg = as_ndarray(RGB_to_oRGB(RGB))

        RGB = xp.tile(xp_as_array(RGB, xp=xp), (6, 1))
        LC_ybC_rg = xp.tile(xp_as_array(LC_ybC_rg, xp=xp), (6, 1))
        xp_assert_close(RGB_to_oRGB(RGB), LC_ybC_rg, atol=TOLERANCE_ABSOLUTE_TESTS)

        RGB = xp_reshape(xp_as_array(RGB, xp=xp), (2, 3, 3), xp=xp)
        LC_ybC_rg = xp_reshape(xp_as_array(LC_ybC_rg, xp=xp), (2, 3, 3), xp=xp)
        xp_assert_close(RGB_to_oRGB(RGB), LC_ybC_rg, atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_domain_range_scale_RGB_to_oRGB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.bratkova2009.RGB_to_oRGB` definition
        domain and range scale support.
        """

        RGB = xp_as_array([0.45620519, 0.03081071, 0.04091952], xp=xp)
        LC_ybC_rg = as_ndarray(RGB_to_oRGB(RGB))

        d_r = (("reference", 1), ("1", 1), ("100", 100))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    RGB_to_oRGB(RGB * factor),
                    LC_ybC_rg * factor,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_RGB_to_oRGB(self) -> None:
        """
        Test :func:`colour.models.rgb.bratkova2009.RGB_to_oRGB` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        RGB_to_oRGB(cases)


class TestoRGB_to_RGB:
    """
    Define :func:`colour.models.rgb.bratkova2009.oRGB_to_RGB` definition unit
    tests methods.
    """

    def test_oRGB_to_RGB(self, xp: ModuleType) -> None:
        """Test :func:`colour.models.rgb.bratkova2009.oRGB_to_RGB` definition."""

        xp_assert_close(
            oRGB_to_RGB(xp_as_array([0.15915606, -0.00656202, 0.42037055], xp=xp)),
            [0.45620519, 0.03081071, 0.04091952],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            oRGB_to_RGB(xp_as_array([0.5146, -0.54654380, -0.26698846], xp=xp)),
            [0.2, 0.6, 0.9],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            oRGB_to_RGB(xp_as_array([0.0, 0.0, 0.0], xp=xp)),
            [0.0, 0.0, 0.0],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            oRGB_to_RGB(xp_as_array([1.0, 0.0, 0.0], xp=xp)),
            [1.0, 1.0, 1.0],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_roundtrip_oRGB_to_RGB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.bratkova2009.oRGB_to_RGB` definition
        round-trip with :func:`colour.models.rgb.bratkova2009.RGB_to_oRGB`
        definition on a sampling of the whole *RGB* cube, including both sides
        of the yellow-blue axis.
        """

        samples = np.linspace(0, 1, 11)
        RGB = np.array(list(product(samples, repeat=3)))

        xp_assert_close(
            oRGB_to_RGB(RGB_to_oRGB(xp_as_array(RGB, xp=xp))),
            RGB,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_oRGB_to_RGB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.bratkova2009.oRGB_to_RGB` definition
        n-dimensional arrays support.
        """

        LC_ybC_rg = xp_as_array([0.15915606, -0.00656202, 0.42037055], xp=xp)
        RGB = as_ndarray(oRGB_to_RGB(LC_ybC_rg))

        LC_ybC_rg = xp.tile(xp_as_array(LC_ybC_rg, xp=xp), (6, 1))
        RGB = xp.tile(xp_as_array(RGB, xp=xp), (6, 1))
        xp_assert_close(oRGB_to_RGB(LC_ybC_rg), RGB, atol=TOLERANCE_ABSOLUTE_TESTS)

        LC_ybC_rg = xp_reshape(xp_as_array(LC_ybC_rg, xp=xp), (2, 3, 3), xp=xp)
        RGB = xp_reshape(xp_as_array(RGB, xp=xp), (2, 3, 3), xp=xp)
        xp_assert_close(oRGB_to_RGB(LC_ybC_rg), RGB, atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_domain_range_scale_oRGB_to_RGB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.bratkova2009.oRGB_to_RGB` definition
        domain and range scale support.
        """

        LC_ybC_rg = xp_as_array([0.15915606, -0.00656202, 0.42037055], xp=xp)
        RGB = as_ndarray(oRGB_to_RGB(LC_ybC_rg))

        d_r = (("reference", 1), ("1", 1), ("100", 100))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    oRGB_to_RGB(LC_ybC_rg * factor),
                    RGB * factor,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_oRGB_to_RGB(self) -> None:
        """
        Test :func:`colour.models.rgb.bratkova2009.oRGB_to_RGB` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        oRGB_to_RGB(cases)
