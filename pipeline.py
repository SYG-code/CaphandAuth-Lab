import logging
import os
import random
import time
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from Utils.Dataset import ImageDataset
from Utils.OCC import SVMOneClassClassifier, VAEOneClassClassifier
from Utils.ParameterSelection import parameter_selection
from Utils.SuperResolution import super_resolution
from Utils.FeatureExtraction import feature_extractor, transform_val

grid_dict = {
    'svm': [{'kernel': ['linear'], 'nu': [0.05, 0.08, 0.1, 0.2, 0.5], 'gamma': ['auto', 'scale']},
            {'kernel': ['poly'], 'nu': [0.05, 0.08, 0.1, 0.2, 0.5], 'gamma': ['auto', 'scale'], 'degree': [2, 3, 4]},
            {'kernel': ['rbf'], 'nu': [0.05, 0.08, 0.1, 0.2, 0.5], 'gamma': ['auto', 'scale']}],
    'vae': {'hidden_size': [128, 160, 192]},
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 注册处理流程是超分——>特征提取——>参数筛选，记录用时

def register(frame_swipes, occ_name):
    time1 = time.time()
    # 超分
    sr_frames = []
    for frames in frame_swipes:
        sr_frames.extend(super_resolution(frames))
    time2 = time.time()

    # 特征提取
    feature_net = torch.load('/mnt/CapPalmAuth/feature_models/agg/feature_swin.pth')
    feature_net.head = nn.Flatten()
    feature_net.eval()

    features = feature_extractor(sr_frames, feature_net, device=DEVICE)
    time3 = time.time()

    # 参数筛选
    if occ_name == 'svm':
        occ = SVMOneClassClassifier()
        n_jobs = -1
        grid = grid_dict['svm']
    else:
        n_jobs = 16
        occ = VAEOneClassClassifier(features[0].shape[-1], device=DEVICE)
        grid = grid_dict['vae']
    clf, thresh = parameter_selection(features, grid, occ, n_jobs, feature_net, device=DEVICE)
    time4 = time.time()

    return clf, thresh, (time2 - time1, time3 - time2, time4 - time3)


def authentication(frames, clf, thresh):
    time1 = time.time()
    # sr_frames = []
    # for frames in frame_swipes:
    #     sr_frames.extend(super_resolution(frames))
    sr_frames = super_resolution(frames)
    time2 = time.time()

    feature_net = torch.load('/mnt/CapPalmAuth/feature_models/agg/feature_swin.pth')
    feature_net.head = nn.Flatten()
    feature_net.eval()

    auth_model = nn.Sequential(feature_net, clf)
    auth_model.to(DEVICE)
    auth_model.eval()

    dataset = ImageDataset(sr_frames, transform_val())
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False)
    for imgs in dataloader:
        imgs = imgs.to(DEVICE)
        confidences = auth_model(imgs)
        result = (confidences >= thresh)
    time3 = time.time()
    return (time2 - time1) / len(frames), (time3 - time2) / len(frames)


train_folders = ['d_q_c_di', 'd_q_c_ver', 'd_q_s_su',
                 'd_s_c_su', 'd_s_s_di', 'd_s_s_ver']


def batch_read(path):
    imgs = []
    path_list = sorted(os.listdir(path))
    for file in path_list:
        imgs.append(cv2.imread(os.path.join(path, file), cv2.IMREAD_GRAYSCALE))
    return imgs


if __name__ == '__main__':
    logging.basicConfig(filename='test.log', level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s')

    img_train_root = '/mnt/CapPalmAuth/dataset/Authentication/train/raw'
    img_test_root = '/mnt/CapPalmAuth/dataset/Authentication/test/raw'

    df = pd.DataFrame(columns=['SR', 'FE', 'PS', 'SR_auth', 'FE_auth'])
    # 预热用户
    users = [61] + [i for i in range(60)]
    for num in users:
        reg_frames = []
        user_data = os.path.join(img_train_root, str(num))
        for dir in os.listdir(user_data):
            if dir in train_folders:
                cur_frames = batch_read(os.path.join(user_data, dir))
                reg_frames.append(cur_frames)
        clf, thresh, reg_times = register(reg_frames, 'vae')

        # auth_frames = []
        user_data = os.path.join(img_test_root, str(num), 'control')
        dir = random.choice(os.listdir(user_data))
        auth_frames = batch_read(os.path.join(user_data, dir))
        # auth_frames.append(cur_frames)
        auth_time = authentication(auth_frames, clf, thresh)
        df.loc[len(df)] = reg_times + auth_time
        logging.info(f'User {num}: {reg_times + auth_time}')
    df.to_csv(f'time_record_VAE.csv', sep=';', index=False)
