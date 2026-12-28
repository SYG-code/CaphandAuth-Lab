import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from app.demo import center_crops, mean_frames
from app.preview import FramePreview, synthetic_frames


class SyntheticFrameTests(unittest.TestCase):
    def test_center_crop_and_forward_average_without_uint8_overflow(self):
        frames = [np.full((8, 16), n, dtype=np.uint8) for n in (200, 220, 240, 252, 100)]
        frames[0][1, 2] = 0
        crops = center_crops(frames)
        self.assertEqual(crops[0].shape, (6, 12))
        self.assertEqual(crops[0][0, 0], 0)
        outputs = mean_frames(crops)
        self.assertEqual([int(frame[1, 1]) for frame in outputs], [228, 203, 197, 176, 100])
        self.assertEqual(outputs[0].dtype, np.uint8)
        np.testing.assert_array_equal(outputs[-1], crops[-1])

    def test_example_is_a_reproducible_moving_grayscale_sequence(self):
        frames = synthetic_frames()
        self.assertGreater(len(frames), 1)
        for frame in frames:
            self.assertEqual(frame.shape, (49, 37))
            self.assertEqual(frame.dtype, np.uint8)
        self.assertFalse(np.array_equal(frames[0], frames[-1]))
        np.testing.assert_array_equal(frames, synthetic_frames())


class FramePreviewTests(unittest.TestCase):
    def setUp(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(root.destroy)
        root.withdraw()
        self.viewer = FramePreview(root)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / "图像序列"
        self.directory.mkdir()

    def choose(self, path):
        with patch("app.preview.filedialog.askdirectory", return_value=str(path)):
            self.viewer.choose_directory()

    def test_local_checks_show_quality_and_keep_input_when_models_are_missing(self):
        viewer = self.viewer
        for name in ("2.png", "10.png"):
            Image.new("L", (2, 2), 17).save(self.directory / name)
        Image.fromarray(np.array([[0, 1], [2, 255]], dtype=np.uint8)).save(self.directory / "1.png")
        with patch("app.preview.model_issues", return_value=["feature_model: /models/missing.pth"]) as check:
            self.choose(self.directory)
            self.assertIn("已读取 3 帧", viewer.status["text"])
            self.assertEqual(viewer.image.getpixel((1, 1)), 255)
            check.assert_not_called()
            viewer.update_idletasks()
            check.assert_called_once_with()
        self.assertIn("恒定帧 2 张", viewer.status["text"])
        self.assertIn("相邻重复帧 1 张", viewer.status["text"])
        self.assertIn("当前帧灰度 0–255", viewer.status["text"])
        self.assertIn("模型预检发现问题", viewer.status["text"])
        self.assertIn("未执行认证", viewer.status["text"])
        self.assertTrue(viewer.run.instate(["disabled"]))
        self.assertTrue(viewer.tabs[1].instate(["disabled"]))
        viewer.next.invoke()
        self.assertNotIn("与上一帧相同", viewer.status["text"])
        viewer.next.invoke()
        self.assertIn("与上一帧相同", viewer.status["text"])
        self.assertIn("当前帧灰度 17–17", viewer.status["text"])
        with patch("app.preview.messagebox.showinfo") as info:
            viewer.details.invoke()
            self.assertIn("/models/missing.pth", info.call_args.args[1])
        viewer.show_example()
        self.assertEqual(viewer.details.winfo_manager(), "")
        self.assertNotIn("模型预检", viewer.status["text"])

    def test_successful_file_check_does_not_run_authentication(self):
        Image.new("L", (3, 2), 7).save(self.directory / "1.png")
        with patch("app.preview.model_issues", return_value=[]):
            self.choose(self.directory)
            self.viewer.update_idletasks()
        self.assertIn("模型文件预检通过", self.viewer.status["text"])
        self.assertIn("未执行认证", self.viewer.status["text"])
        self.assertEqual(len(self.viewer.outputs), 1)

    def test_return_to_example_cancels_pending_checks(self):
        Image.new("L", (3, 2), 7).save(self.directory / "1.png")
        with patch("app.preview.inspect_frames") as inspect:
            self.choose(self.directory)
            self.viewer.show_example()
            self.viewer.update_idletasks()
            inspect.assert_not_called()
        self.assertIn("合成输入", self.viewer.status["text"])

    def test_close_cancels_scheduled_check(self):
        viewer = self.viewer
        viewer.show_sequence("local", synthetic_frames())
        pending = viewer.pending_check
        self.assertIn(pending, viewer.tk.call("after", "info"))
        viewer.destroy()
        self.assertNotIn(pending, viewer.tk.call("after", "info"))

    def test_demo_keeps_frame_index_and_exposes_each_stage(self):
        viewer = self.viewer
        self.assertTrue(viewer.tabs[1].instate(["disabled"]))
        viewer.next.invoke()
        viewer.run.invoke()
        self.assertIn("测试替身", viewer.status["text"])
        self.assertIn("未执行认证", viewer.status["text"])
        self.assertIn("第 2 至 5 帧", viewer.status["text"])
        self.assertEqual(viewer.stage.get(), 2)
        expected = np.mean([f[6:43, 4:33] for f in viewer.frames[1:5]], axis=0)
        np.testing.assert_array_equal(viewer.image, expected.astype(np.uint8))
        viewer.tabs[1].invoke()
        np.testing.assert_array_equal(viewer.image, viewer.frames[1][6:43, 4:33])
        viewer.tabs[0].invoke()
        np.testing.assert_array_equal(viewer.image, viewer.frames[1])
        viewer.run.invoke()
        self.assertEqual(viewer.index, 1)

    def test_local_input_clears_demo_and_disables_substitutes(self):
        viewer = self.viewer
        viewer.run.invoke()
        Image.new("L", (3, 2), 18).save(self.directory / "1.png")
        self.choose(self.directory)
        self.assertEqual(viewer.stage.get(), 0)
        self.assertTrue(viewer.run.instate(["disabled"]))
        self.assertTrue(viewer.tabs[1].instate(["disabled"]))
        self.assertTrue(viewer.tabs[2].instate(["disabled"]))
        self.assertEqual(len(viewer.outputs), 1)
        self.assertNotIn("已完成裁剪和聚合", viewer.status["text"])
        self.assertEqual(viewer.image.getpixel((0, 0)), 18)
        viewer.show_example()
        self.assertTrue(viewer.run.instate(["!disabled"]))
        self.assertTrue(viewer.tabs[2].instate(["disabled"]))

    def test_natural_order_navigation_and_return_to_example(self):
        for number in (10, 1, 2):
            Image.new("L", (3, 2), number).save(self.directory / f"{number}.png")
        self.choose(self.directory)
        self.assertEqual(self.viewer.source["text"], str(self.directory))
        self.assertIn("1 / 3", self.viewer.info["text"])
        self.assertIn("3 × 2", self.viewer.info["text"])
        self.assertTrue(self.viewer.previous.instate(["disabled"]))
        for value in (1, 2, 10):
            self.assertEqual(self.viewer.image.getpixel((0, 0)), value)
            self.viewer.next.invoke()
        self.assertTrue(self.viewer.next.instate(["disabled"]))
        self.viewer.previous.invoke()
        self.assertEqual(self.viewer.image.getpixel((0, 0)), 2)
        self.viewer.show_example()
        self.assertIn("合成示例", self.viewer.source["text"])
        self.assertEqual(self.viewer.index, 0)
        self.assertEqual(self.viewer.image.size, (37, 49))

    def test_single_frame_and_cancel(self):
        Image.new("L", (5, 4)).save(self.directory / "1.png")
        self.choose(self.directory)
        self.choose("")
        self.assertEqual(self.viewer.source["text"], str(self.directory))
        self.assertTrue(self.viewer.previous.instate(["disabled"]))
        self.assertTrue(self.viewer.next.instate(["disabled"]))

    def test_input_errors_identify_path_and_keep_previous_preview(self):
        self.viewer.next.invoke()
        previous = self.viewer.image
        with patch("app.preview.messagebox.showerror") as error:
            self.choose(self.directory)
            self.assertIn(str(self.directory), error.call_args.args[1])
            Image.new("L", (5, 4)).save(self.directory / "1.png")
            bad = self.directory / "2.png"
            bad.write_bytes(b"bad image")
            self.choose(self.directory)
            self.assertIn(str(bad), error.call_args.args[1])
            Image.new("L", (2, 3)).save(bad)
            self.choose(self.directory)
            self.assertIn(str(bad), error.call_args.args[1])
            self.assertIn("expected frame shape", error.call_args.args[1])
            self.assertEqual(error.call_count, 3)
        self.assertIs(self.viewer.image, previous)
        self.assertIn("合成示例", self.viewer.source["text"])
