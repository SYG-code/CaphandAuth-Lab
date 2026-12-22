import tempfile
import unittest
from pathlib import Path

import numpy as np

from Utils.CapImgCSV import _decode_frame, read_capimg_csv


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


class CsvTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "frames.csv"

    def read(self, text, shape=(2, 1)):
        self.path.write_text(text, encoding="utf-8")
        return read_capimg_csv(self.path, shape)

    def test_invalid_shapes(self):
        for shape in (None, 3, (), (2,), (2, 3, 1), (0, 1), (1, -1), (1.5, 1), (True, 2)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "frames.csv.*width, height"):
                self.read("Matrix\n[1]\n", shape)

    def test_large_neighboring_values_remain_distinct(self):
        frames = self.read("Matrix\n[9007199254740992 9007199254740993]\n")
        np.testing.assert_array_equal(frames, [[[0, 255]]])

    def test_header_order_bom_and_extra_columns(self):
        frames = self.read('\ufeffTimeStamp,MATRIX,Size\n9,"[-1, 1]",2\n2,[40 30],2\n')
        np.testing.assert_array_equal(frames, [[[0, 255]], [[255, 0]]])

    def test_blank_lines_and_quoted_line_break(self):
        frames = self.read('Matrix\n\n"[1\n2]"\n')
        np.testing.assert_array_equal(frames, [[[0, 255]]])

    def test_missing_or_ambiguous_column(self):
        for header in ("", "Index,Value", "Matrix,MATRIX"):
            with self.subTest(header=header), self.assertRaisesRegex(
                ValueError, r"frames\.csv.*one Matrix column"
            ):
                self.read(header + "\n")

    def test_no_records(self):
        with self.assertRaisesRegex(ValueError, "frames.csv.*no matrix records"):
            self.read("Matrix\n\n")

    def test_error_identifies_file_line_and_length(self):
        with self.assertRaisesRegex(ValueError, r"frames\.csv, line 4: .*expected 2 .* got 3"):
            self.read("Matrix\n[1 2]\n\n[1 2 3]\n")

    def test_malformed_records(self):
        for row in ('"[1, 2]', "[1, 2]", '"[1, x]"', '""'):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "frames.csv, line 2"):
                self.read("Matrix\n" + row)

    def test_bad_encoding(self):
        self.path.write_bytes(b"Matrix\n[\xff 1]\n")
        with self.assertRaisesRegex(ValueError, "frames.csv.*UTF-8"):
            read_capimg_csv(self.path, (2, 1))
