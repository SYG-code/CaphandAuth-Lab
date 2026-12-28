import cv2
import torch
import numpy as np
from collections import OrderedDict
import torch.nn.functional as F
from torch.autograd import Variable
import matplotlib.pyplot as plt

from Utils.Resources import DEFAULT_PATHS
from Utils.WeakAlign.CNNGeometricModel import TwoStageCNNGeometric
from Utils.WeakAlign.Transformation import GeometricTnf

use_cuda = torch.cuda.is_available()


class WeakAlign:
    def __init__(self, model_path=DEFAULT_PATHS.alignment):
        """
        加载模型

        :param model_path: 模型权重文件
        """
        self.model_aff_tps_path = model_path
        self.feature_extraction_cnn = 'resnet101'
        # load权重
        self.model = TwoStageCNNGeometric(use_cuda=use_cuda, feature_extraction_cnn=self.feature_extraction_cnn)
        checkpoint = torch.load(self.model_aff_tps_path, map_location=lambda storage, loc: storage)
        checkpoint['state_dict'] = OrderedDict(
            [(k.replace('vgg', 'model'), v) for k, v in checkpoint['state_dict'].items()])
        self.model.load_state_dict(checkpoint['state_dict'])
        # 定义一些变换
        self.affTnf = GeometricTnf(geometric_model='affine', use_cuda=use_cuda)
        self.tpsTnf = GeometricTnf(geometric_model='tps', use_cuda=use_cuda)
        self.resizeCNN = GeometricTnf(out_h=240, out_w=240, use_cuda=use_cuda)
        self.model.eval()
        self.offset_col = None
        self.offset_row = None

    def transform(self, source_frames, target_frame, flexible=True):
        self.resizeTgt = GeometricTnf(out_h=target_frame.shape[1], out_w=target_frame.shape[2], use_cuda=use_cuda)
        source_batch_var = self.preprocess(source_frames)
        target_frame_var = self.preprocess([target_frame] * len(source_frames))
        batch = {'source_image': source_batch_var, 'target_image': target_frame_var}
        theta_aff, theta_aff_tps = self.model(batch)
        if flexible:
            warped_image = self.affTpsTnf(batch['source_image'], theta_aff, theta_aff_tps)
        else:
            warped_image = self.affTnf(batch['source_image'], theta_aff)
        warped_image = self.resizeTgt(warped_image).data.cpu().numpy()

        return warped_image.transpose(0, 2, 3, 1)

    def preprocess(self, img_tensors):
        # image = self.padding(input_img)
        # (W,H) -> (3,W,H)
        # image = np.expand_dims(cv2.cvtColor(input_img, cv2.COLOR_GRAY2RGB).transpose(2, 0, 1), 0)
        # image = torch.Tensor(image.astype(np.float32) / 255.0)

        input_imgs = torch.stack(img_tensors)
        # convert to torch Variable
        image_var = Variable(input_imgs, requires_grad=False)

        # Normalize image
        # image_var = self.normalize_image(image_var)
        if use_cuda:
            image_var = image_var.cuda()

        # Resize image using bilinear sampling with identity affine tnf
        image_var = self.resizeCNN(image_var)

        return image_var

    def affTpsTnf(self, source_images, theta_aff, theta_aff_tps):
        sampling_grid = self.tpsTnf(image_batch=source_images,
                                    theta_batch=theta_aff_tps,
                                    return_warped_image=False,
                                    return_sampling_grid=True)
        X = sampling_grid[:, :, :, 0]
        Y = sampling_grid[:, :, :, 1]
        theta_aff = theta_aff.unsqueeze(-1).unsqueeze(-1)
        Xp = X * theta_aff[:, 0] + Y * theta_aff[:, 1] + theta_aff[:, 2]
        Yp = X * theta_aff[:, 3] + Y * theta_aff[:, 4] + theta_aff[:, 5]
        sg = torch.stack([Xp, Yp], dim=3)
        warped_image_batch = F.grid_sample(source_images, sg, align_corners=True)

        return warped_image_batch


if __name__ == "__main__":
    # load the model
    model = WeakAlign()

    # 种子帧图像处理：io.imread、padding interpolation（这些原来的里面应该有，最终的target_image是(272，272) 放大八倍）
    target_image_path = '1677130444150/1677130446038.png'
    target_image = cv2.imread(target_image_path)
    height, width = (8 * i for i in target_image.shape)
    target_image = cv2.resize(target_image, (width, height), interpolation=cv2.INTER_LANCZOS4)  # 272,272
    frame_sum = target_image
    # align_list 保存每个子序列中每个图像和种子帧对齐后的结果 为了显示图像 其实可以不用
    align_list = []
    # 子序列中除了种子帧之外的三张图像
    source_image_path = ['1677130444150/1677130446151.png', '1677130444150/1677130444354.png',
                         '1677130444150/1677130444461.png']

    for i in range(3):
        src_path = source_image_path[i]
        source_image = cv2.imread(src_path)
        # interpolation
        source_image = cv2.resize(source_image, (width, height), interpolation=cv2.INTER_LANCZOS4)

        # 对齐 这里的source_image, target_image的维度都是（272，272） 还没变成3通道
        frame_align = model.transform(source_image, target_image)
        # 保存每一次对齐后的结果
        align_list.append(frame_align)
        # 累加
        frame_sum += frame_align[0]

    frame_sum = frame_sum / 4
    # show
    N_subplots = 4
    fig, axs = plt.subplots(2, 2)
    axs[0][0].imshow(align_list[0])
    axs[0][0].set_title('1677130446151_align')
    axs[0][1].imshow(align_list[1])
    axs[0][1].set_title('1677130444354_align')
    axs[1][0].imshow(align_list[2])
    axs[1][0].set_title('1677130444461_align')
    axs[1][1].imshow(frame_sum)
    axs[1][1].set_title('overlapped')
    # axs[2].imshow(warped_image_tps)
    # axs[2].set_title('tps')

    fig.set_dpi(150)
    plt.show()
    # 用cv2保存图像 之前那个plt不知道为啥不行了 cv2要求范围在(0,255)之间 又变回去 进行显示
    frame_sum = (frame_sum * 255).astype(np.uint8)
    cv2.imwrite('result/1677130446038.png', frame_sum)
