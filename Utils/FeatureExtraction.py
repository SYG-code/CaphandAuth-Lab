import math
import cv2
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision.transforms import transforms, InterpolationMode
from PIL import Image

from Utils.Dataset import ImageDataset


class LetterBox:
    # LetterBox class for image preprocessing, i.e. T.Compose([LetterBox(size), ToTensor()])
    def __init__(self, size=(640, 640), interpolation=cv2.INTER_LINEAR, auto=False, stride=32):
        super().__init__()
        self.h, self.w = (size, size) if isinstance(size, int) else size
        self.interp = interpolation
        self.auto = auto  # pass max size integer, automatically solve for short side using stride
        self.stride = stride  # used with auto

    def __call__(self, im):  # im = np.array HWC
        if not isinstance(im, np.ndarray):
            im = np.array(im)
        imh, imw = im.shape[:2]
        r = min(self.h / imh, self.w / imw)  # ratio of new/old
        h, w = round(imh * r), round(imw * r)  # resized image
        hs, ws = (math.ceil(x / self.stride) * self.stride for x in (h, w)) if self.auto else self.h, self.w
        top, left = round((hs - h) / 2 - 0.1), round((ws - w) / 2 - 0.1)
        im_out = np.full((self.h, self.w), 0, dtype=im.dtype)
        im_out[top:top + h, left:left + w] = cv2.resize(im, (w, h), interpolation=self.interp)
        return Image.fromarray(im_out)
    

def transform_train(resize=224):
    torch.manual_seed(114514)
    return transforms.Compose([
        LetterBox(resize),
        transforms.RandomRotation(90, interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ])


def transform_val(resize=224):
    return transforms.Compose([
        # transforms.Grayscale(),
        LetterBox(resize),
        transforms.ToTensor(),
    ])


def feature_extractor(frames: list[np.ndarray], feature_net: nn.Module, device):
    dataset_train = ImageDataset(frames, transform=transform_train())
    dataloader = DataLoader(dataset_train, batch_size=128, shuffle=False)
    feature_net.to(device)

    features = []
    with torch.no_grad():
        for inputs in dataloader:
            inputs = inputs.to(device)
            outputs = feature_net(inputs)
            if isinstance(outputs, torch.Tensor):
                outputs = outputs.cpu()
            features.extend(outputs)
    return features
