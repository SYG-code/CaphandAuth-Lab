from functools import cached_property

import cv2
import numpy as np
import torch

from Utils.Resources import DEFAULT_PATHS


def _checked_frames(frames, *, same_size):
    """Raw swipe frames share a shape, but clipped crops can differ in size."""
    if not isinstance(frames, (list, tuple)):
        try:
            frames = list(frames)
        except TypeError as exc:
            raise ValueError('Expected a sequence of grayscale frames') from exc
    for index, frame in enumerate(frames):
        if not isinstance(frame, np.ndarray) or frame.ndim != 2 or not frame.size:
            raise ValueError(f'Frame {index} must be a nonempty grayscale array')
        if frame.dtype != np.uint8:
            raise ValueError(f'Frame {index} must have dtype uint8, got {frame.dtype}')
        if same_size and frame.shape != frames[0].shape:
            raise ValueError(f'Frame {index} has shape {frame.shape}, expected {frames[0].shape}')
    return frames


def crop_tracking_frame(frame, success, box):
    """Clip an xywh box to the frame, returning None for unusable results."""
    if not success or box is None or frame is None or frame.ndim != 2 or not frame.size:
        return None
    try:
        coords = np.asarray(box, dtype=float)
    except (TypeError, ValueError):
        return None
    if coords.shape != (4,) or not np.isfinite(coords).all():
        return None
    x, y, width, height = coords
    if width <= 0 or height <= 0:
        return None
    rows, cols = frame.shape
    left = max(0, int(np.floor(x)))
    top = max(0, int(np.floor(y)))
    right = min(cols, int(np.ceil(x + width)))
    bottom = min(rows, int(np.ceil(y + height)))
    if right <= left or bottom <= top:
        return None
    return frame[top:bottom, left:right]


class Yolo:
    def __init__(self, model_path: str = str(DEFAULT_PATHS.model_dir / 'yolo.onnx'), width: int = 800, height: int = 800,
                 ct: float = 0.6, st: float = 0.25, nmst: float = 0.4) -> None:
        """
        使用 yolo 模型进行进行目标识别

        :param model_path: 模型路径
        :param width: 模型需要的输入图像宽度，默认800像素
        :param height: 模型需要的输入图像高度，默认800像素
        :param ct: 置信度阈值，默认0.6
        :param st: 分数阈值，默认0.25
        :param nmst: 非极大值抑制阈值，默认0.4
        """
        self.offset_w = 0
        self.offset_h = 0
        self.box = [0, 0, 0, 0]
        self.preds = None
        self.input = None
        self.net = cv2.dnn.readNet(model_path)
        self.INPUT_WIDTH = width
        self.INPUT_HEIGHT = height
        self.CONFIDENCE_THRESHOLD = ct
        self.SCORE_THRESHOLD = st
        self.NMS_THRESHOLD = nmst

    def format(self) -> None:
        """
        格式化输入图片，以匹配模型输入

        :return: None
        """
        h, w = self.img.shape[:2]
        _max = max(w, h)
        self.input = np.zeros((_max, _max, 3), np.uint8)
        self.offset_w = (_max - w) >> 1
        self.offset_h = (_max - h) >> 1
        self.input[self.offset_h: h + self.offset_h, self.offset_w: w + self.offset_w] = self.img

    def detect(self) -> None:
        """
        将图片给模型进行推理，结果保存在 preds 中

        :return: None
        """
        blob = cv2.dnn.blobFromImage(self.input, 1 / 255.0, (self.INPUT_WIDTH, self.INPUT_HEIGHT), swapRB=True,
                                     crop=False)
        self.net.setInput(blob)
        self.preds = self.net.forward()

    def wrap_detection(self):
        """
        处理模型预测的数据，过滤识别出的边界框

        :return: None
        """
        self.box = [0, 0, 0, 0]
        max_confidence = self.CONFIDENCE_THRESHOLD
        found = False

        pred = self.preds[0]

        image_width, image_height, _ = self.input.shape

        x_factor = image_width / self.INPUT_WIDTH
        y_factor = image_height / self.INPUT_HEIGHT

        for r, row in enumerate(pred):
            confidence = row[4]
            if np.isfinite(confidence) and confidence >= max_confidence and np.isfinite(row[:4]).all():
                max_confidence = confidence
                found = True
                x, y, w, h = row[0].item(), row[1].item(), row[2].item(), row[3].item()
                left = int((x - 0.5 * w) * x_factor - self.offset_w)
                top = int((y - 0.5 * h) * y_factor - self.offset_h)
                width = int(w * x_factor)
                height = int(h * y_factor)
                self.box = np.array([left, top, width, height])

        if not found:
            return
        # 检验所得边界框是否符合要求
        indexes = cv2.dnn.NMSBoxes([self.box], [max_confidence], self.SCORE_THRESHOLD, self.NMS_THRESHOLD, top_k=1)

        if indexes is None or len(indexes) == 0:
            self.box = [0, 0, 0, 0]

    def detect_box(self, img: np.ndarray) -> list[int]:
        """
        yolo 图像识别 pipeline

        :param img: 待识别图像
        :return: 边界框
        """
        self.img = img
        self.format()
        self.detect()
        self.wrap_detection()
        return self.box


class YOLOv8(Yolo):
    def __init__(self, model_path: str = str(DEFAULT_PATHS.detector), width: int = 800, height: int = 800,
                 ct: float = 0.6, st: float = 0.25, nmst: float = 0.4):
        super().__init__(model_path, width, height, ct, st, nmst)

    def wrap_detection(self):
        self.box = [0, 0, 0, 0]
        image_width, image_height, _ = self.input.shape
        x_factor = image_width / self.INPUT_WIDTH
        y_factor = image_height / self.INPUT_HEIGHT

        pred = self.preds[0]
        if pred.ndim != 2 or pred.shape[0] < 5 or pred.shape[1] == 0:
            return
        scores = np.where(np.isfinite(pred[4:]), pred[4:], -np.inf)
        _, max_confidence, _, (index_x, _) = cv2.minMaxLoc(scores)
        if max_confidence < self.CONFIDENCE_THRESHOLD or not np.isfinite(pred[:4, index_x]).all():
            return
        x, y, w, h = pred[0][index_x], pred[1][index_x], pred[2][index_x], pred[3][index_x]
        left = int((x - 0.5 * w) * x_factor - self.offset_w)
        top = int((y - 0.5 * h) * y_factor - self.offset_h)
        width = int(w * x_factor)
        height = int(h * y_factor)
        self.box = np.array([left, top, width, height])

        indexes = cv2.dnn.NMSBoxes([self.box], [max_confidence], self.SCORE_THRESHOLD, self.NMS_THRESHOLD, top_k=1)

        if indexes is None or len(indexes) == 0:
            self.box = [0, 0, 0, 0]


class Track:
    def __init__(self, frames: list[np.ndarray], yolo: Yolo, *, paths=DEFAULT_PATHS) -> None:
        """
        跟踪图片序列中的目标

        :param frames: 图片序列
        """
        frames = _checked_frames(frames, same_size=True)
        if not frames:
            raise ValueError('Frame sequence must not be empty')
        self.frames = frames
        self.HEIGHT, self.WIDTH = self.frames[0].shape
        # 需要将灰度图转换成RGB才能进行跟踪
        cvt_frame = cv2.cvtColor(self.frames[len(self.frames) >> 1], cv2.COLOR_GRAY2RGB)
        # 放大到接近 800*800 像素才能喂给 yolo 进行识别
        resized_frame = cv2.resize(cvt_frame, (self.WIDTH << 4, self.HEIGHT << 4), interpolation=cv2.INTER_NEAREST)
        # start = time.time()
        # 用 yolo 识别第一帧手掌位置
        box = yolo.detect_box(resized_frame)
        # end = time.time()

        # 将预测的坐标转化回来
        try:
            box = np.asarray(box, dtype=float)
        except (ValueError, TypeError):
            raise ValueError('Detection produced no valid initial bounding box') from None
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError('Detection produced no valid initial bounding box')
        box = [round(coordinate / 16) for coordinate in box]
        if crop_tracking_frame(self.frames[len(self.frames) >> 1], True, box) is None:
            raise ValueError('Detection produced no valid initial bounding box')
        x, y, w, h = box
        right, bottom = min(self.WIDTH, x + w), min(self.HEIGHT, y + h)
        x, y = max(0, x), max(0, y)
        box = (x, y, right - x, bottom - y)

        # cv2.rectangle(cvt_frame, box, (255, 255, 0), 1)
        # show(cvt_frame, 'test')

        params = cv2.TrackerNano_Params()
        params.backbone = str(paths.backbone)
        params.neckhead = str(paths.tracker_head)
        self.tracker = cv2.TrackerNano_create(params)
        if self.tracker.init(cvt_frame, box) is False:
            raise ValueError('Tracker initialization failed')

    def tracking(self) -> list[np.ndarray]:
        """
        逐帧跟踪目标

        :return: 从各帧中截取的目标列表
        """
        captures = []

        for frame in self.frames:
            # start = time.time()
            # 将图片放大后再进行跟踪

            # 在原图上进行跟踪
            flag, box = self.tracker.update(cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB))
            capture = crop_tracking_frame(frame, flag, box)
            if capture is not None:
                captures.append(capture)
        if not captures:
            raise ValueError('Tracking produced no valid image crops')
        return captures


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


class Aggregate:
    def __init__(self,
                 frames: list[np.ndarray],
                 magnification: int,
                 seed: int = None, *, paths=DEFAULT_PATHS) -> None:
        """
        将图片序列聚合为一张包含运动模糊的图片

        :param frames: 图片序列
        :param seed: 种子帧编号
        :param magnification: 图片放大倍数
        :param paths: 模型路径配置
        """
        frames = _checked_frames(frames, same_size=False)
        if not frames:
            raise ValueError('Aggregation requires nonempty grayscale frames')
        self.mag = _positive_int(magnification, 'Magnification')
        if seed is None:
            seed = len(frames) // 2
        if (isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
                or not -len(frames) <= int(seed) < len(frames)):
            raise ValueError(f'Seed must be a valid index for {len(frames)} frames')
        self.seed = int(seed)
        self._alignment_path = paths.alignment

        # 需要将图片上采样
        self.interp = cv2.INTER_LANCZOS4

        self.frames = [cv2.resize(frame, (frame.shape[1] * self.mag, frame.shape[0] * self.mag),
                                  interpolation=self.interp) for frame in frames]
        self.seed_frame = self.frames[self.seed]
        self.height, self.width = self.seed_frame.shape
        self.sum = np.zeros(self.seed_frame.shape, dtype=np.float32)

    @cached_property
    def align_model(self):
        from Utils.WeakAlign.WeakAlign import WeakAlign

        return WeakAlign(model_path=self._alignment_path)

    def _alignment_tensors(self):
        """Center the crops on a common canvas and convert to normalized CHW tensors."""
        height = max(frame.shape[0] for frame in self.frames)
        width = max(frame.shape[1] for frame in self.frames)
        tensors = []
        for frame in self.frames:
            h, w = frame.shape
            top, left = (height - h) // 2, (width - w) // 2
            canvas = np.zeros((height, width), dtype=np.uint8)
            canvas[top:top + h, left:left + w] = frame
            gray = torch.from_numpy(canvas).float().div_(255)
            tensors.append(gray.expand(3, -1, -1))
        return tensors

    def _aligned_gray(self, sources, target, flexible=True):
        aligned = self.align_model.transform(sources, target, flexible)
        expected = (len(sources), target.shape[1], target.shape[2], 3)
        if not isinstance(aligned, np.ndarray) or aligned.shape != expected:
            raise ValueError(f'Expected aligned shape {expected}, got {getattr(aligned, "shape", None)}')
        gray = aligned[..., 0]
        if not np.issubdtype(gray.dtype, np.floating) or not np.isfinite(gray).all():
            raise ValueError('Alignment must return finite floating-point pixels')
        return np.clip(gray, 0, 1) * 255

    def img_align(self, flexible: bool = True, iterations: int = 100, termination_eps: float = 1e-6) -> np.ndarray:
        """
        图像插值后对齐，并合并为一张图像

        :param flexible: 是否是柔性物体
        :param iterations: 迭代次数，默认为100
        :param termination_eps: 两次迭代的相关系数增量阈值
        :return: 序列合成后的图像
        """

        tensors = self._alignment_tensors()
        target = tensors[self.seed]
        aligned = self._aligned_gray(tensors, target, flexible)
        # Only the seed region belongs to the requested output, excluding padding.
        top = (target.shape[1] - self.height) // 2
        left = (target.shape[2] - self.width) // 2
        region = aligned[:, top:top + self.height, left:left + self.width]
        self.sum = np.mean(region, axis=0, dtype=np.float32)
        return self.sum

    def aligned_dataset(self, num: int) -> list[np.ndarray]:
        num = _positive_int(num, 'Alignment window')
        ret_pics = []
        tensors = self._alignment_tensors()
        for index, seed_frame in enumerate(tensors):
            window = tensors[index:index + num]
            aligned = self._aligned_gray(window, seed_frame)
            ret_pics.append(np.mean(aligned, axis=0).astype(np.uint8))

        return ret_pics


def super_resolution(frames, *, paths=DEFAULT_PATHS):
    frames = _checked_frames(frames, same_size=True)
    if not frames:
        raise ValueError('Frame sequence must not be empty')
    yolo = YOLOv8(model_path=str(paths.detector))
    tracker = Track(frames, yolo, paths=paths)
    caps = tracker.tracking()
    res = Aggregate(caps, 8, paths=paths).aligned_dataset(4)

    return res
