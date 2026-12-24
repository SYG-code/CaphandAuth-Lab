import logging
import os
import random
import time
from dataclasses import dataclass
from typing import Any

from Utils.Resources import DEFAULT_PATHS, PipelinePaths, check_resources

grid_dict = {
    'svm': [{'kernel': ['linear'], 'nu': [0.05, 0.08, 0.1, 0.2, 0.5], 'gamma': ['auto', 'scale']},
            {'kernel': ['poly'], 'nu': [0.05, 0.08, 0.1, 0.2, 0.5], 'gamma': ['auto', 'scale'], 'degree': [2, 3, 4]},
            {'kernel': ['rbf'], 'nu': [0.05, 0.08, 0.1, 0.2, 0.5], 'gamma': ['auto', 'scale']}],
    'vae': {'hidden_size': [128, 160, 192]},
}


def _load_feature_net(paths, device):
    import torch

    # The original checkpoint contains a complete module. Only load trusted files.
    model = torch.load(paths.feature_model, map_location=device, weights_only=False)
    model.head = torch.nn.Flatten()
    return model.eval()


@dataclass(frozen=True)
class RegistrationResult:
    """A fitted classifier and its matching threshold, plus stage times in seconds."""

    classifier: Any
    threshold: float
    timings: tuple[float, float, float]
    occ_name: str
    sample_count: int

def register_result(frame_swipes, occ_name, *, paths=DEFAULT_PATHS):
    """Fit one classifier for all swipes and calibrate its inclusive cutoff."""
    if occ_name not in grid_dict:
        raise ValueError("occ_name must be 'svm' or 'vae'")
    frame_swipes = list(frame_swipes)
    if not frame_swipes or any(len(frames) == 0 for frames in frame_swipes):
        raise ValueError("Registration requires non-empty swipes")
    check_resources(paths, stage="registration")
    import torch
    from Utils.OCC import SVMOneClassClassifier, VAEOneClassClassifier
    from Utils.ParameterSelection import parameter_selection
    from Utils.SuperResolution import super_resolution
    from Utils.FeatureExtraction import feature_extractor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    time1 = time.perf_counter()
    # 超分
    sr_frames = []
    for frames in frame_swipes:
        sr_frames.extend(super_resolution(frames, paths=paths))
    time2 = time.perf_counter()
    if len(sr_frames) < 5:
        raise ValueError("Five-fold registration requires at least 5 aggregated frames")

    # 特征提取
    feature_net = _load_feature_net(paths, device)
    features = feature_extractor(sr_frames, feature_net, device=device)
    time3 = time.perf_counter()

    # 参数筛选
    if occ_name == 'svm':
        occ = SVMOneClassClassifier()
        n_jobs = -1
        grid = grid_dict['svm']
    else:
        n_jobs = 16
        occ = VAEOneClassClassifier(features[0].shape[-1], device=device)
        grid = grid_dict['vae']
    clf, thresh = parameter_selection(features, grid, occ, n_jobs, feature_net,
                                      device=device, negative_root=paths.negative_root)
    time4 = time.perf_counter()
    timings = (time2 - time1, time3 - time2, time4 - time3)
    return RegistrationResult(clf, float(thresh), timings, occ_name, len(features))


def register(frame_swipes, occ_name, *, paths=DEFAULT_PATHS):
    """Keep the original (classifier, threshold, (SR, FE, PS)) tuple."""
    result = register_result(frame_swipes, occ_name, paths=paths)
    return result.classifier, result.threshold, result.timings


@dataclass(frozen=True)
class AuthenticationResult:
    """Frame-aligned inlier scores, decisions and average seconds per input frame."""

    scores: tuple[float, ...]
    threshold: float
    decisions: tuple[bool, ...]
    timings: tuple[float, float]

    @property
    def accepted_count(self):
        return sum(self.decisions)

    @property
    def acceptance_rate(self):
        return self.accepted_count / len(self.decisions)


def authentication_result(frames, clf, thresh, *, paths=DEFAULT_PATHS):
    """Return all batches in order. A frame passes when score >= thresh."""
    if len(frames) == 0:
        raise ValueError("Authentication requires at least one frame")
    check_resources(paths, stage="authentication")
    import torch
    from torch.utils.data import DataLoader
    from Utils.Dataset import ImageDataset
    from Utils.FeatureExtraction import transform_val
    from Utils.Scores import decide_scores, score_vector
    from Utils.SuperResolution import super_resolution

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    time1 = time.perf_counter()
    sr_frames = super_resolution(frames, paths=paths)
    time2 = time.perf_counter()
    if len(sr_frames) != len(frames):
        raise ValueError("Expected one aggregated image per input frame")

    feature_net = _load_feature_net(paths, device)
    auth_model = torch.nn.Sequential(feature_net, clf)
    auth_model.to(device)
    auth_model.eval()

    dataset = ImageDataset(sr_frames, transform_val())
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False)
    scores = []
    with torch.no_grad():
        for imgs in dataloader:
            outputs = auth_model(imgs.to(device))
            scores.extend(score_vector(outputs, expected=len(imgs)).tolist())
    decisions = decide_scores(scores, thresh)
    time3 = time.perf_counter()
    timings = ((time2 - time1) / len(frames), (time3 - time2) / len(frames))
    return AuthenticationResult(tuple(scores), float(thresh), tuple(decisions), timings)


def authentication(frames, clf, thresh, *, paths=DEFAULT_PATHS):
    """Keep the original pair of per-frame timings (SR_auth, FE_auth)."""
    return authentication_result(frames, clf, thresh, paths=paths).timings


train_folders = ['d_q_c_di', 'd_q_c_ver', 'd_q_s_su',
                 'd_s_c_su', 'd_s_s_di', 'd_s_s_ver']


def batch_read(path, *, shape=None):
    """Read an image directory or a matrix CSV with shape=(width, height)."""
    from Utils.FrameInput import load_frames

    return load_frames(path, shape=shape)


if __name__ == '__main__':
    import pandas as pd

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
