import unittest

import numpy as np

from Utils.CapImgCSV import _decode_frame, _validate_shape


class MatrixTests(unittest.TestCase):
    def test_width_first_shape_and_signed_values(self):
        actual = _decode_frame("[ -10  0 10  20 30 40 ]", (3, 2))
        self.assertEqual(actual.dtype, np.uint8)
        np.testing.assert_array_equal(actual, [[0, 51, 102], [153, 204, 255]])

    def test_java_array_and_fractional_gray_values(self):
        actual = _decode_frame("[1000, 500, 0]", (1, 3))
        np.testing.assert_array_equal(actual, [[255], [127], [0]])

    def test_constant_frame_is_black(self):
        with np.errstate(all="raise"):
            actual = _decode_frame("[-3 -3 -3 -3]", (2, 2))
        self.assertEqual(actual.dtype, np.uint8)
        np.testing.assert_array_equal(actual, np.zeros((2, 2)))

    def test_wrong_value_count(self):
        with self.assertRaisesRegex(ValueError, "expected 6 .* got 5"):
            _decode_frame("[1 2 3 4 5]", (3, 2))

    def test_rejects_partial_numbers_and_empty_elements(self):
        for field in ("", "[]", "[1.5]", "[2x3]", "[1,,2]", "[--1]", "[NaN]", "[1 2,3]"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                _decode_frame(field, (1, 1))

    def test_invalid_shapes(self):
        for shape in (None, 3, (), (2,), (2, 3, 1), (0, 1), (1, -1), (1.5, 1), (True, 2)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "width, height"):
                _validate_shape(shape)
