from typing import Optional
import numpy as np
from scipy import interpolate, optimize
from sklearn import metrics
from sklearn.model_selection import GridSearchCV, KFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from Utils.Dataset import MultiFolder
from Utils.FeatureExtraction import transform_val


def cal_neg_scores(dataset_path, clf, feature_net, device):
    dataset = MultiFolder({'0': dataset_path}, transform=transform_val())
    model = nn.Sequential(feature_net, clf)
    dataloader = DataLoader(dataset, batch_size=128, shuffle=False, pin_memory=True, pin_memory_device=device.type)

    neg_scores = []
    for inputs, _ in dataloader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        # Handle VAE Classifier
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        if isinstance(outputs, torch.Tensor):
            outputs = outputs.cpu()
        neg_scores.extend(outputs)
    return neg_scores


def calculate_fpr_tpr(y_true, y_score, pos_label=0) -> tuple:
    # Calculate TPR and FPR
    fpr, tpr, thresholds = metrics.roc_curve(y_true, y_score, pos_label=pos_label, drop_intermediate=False)
    return fpr, tpr, thresholds


def calculate_eer(fpr, tpr, thresholds: Optional[list] = None):
    # Calculate EER
    eer = optimize.brentq(lambda x: 1. - x - interpolate.interp1d(fpr, tpr)(x), 0., 1.)
    if thresholds is not None:
        eer_threshold = thresholds[np.argmin(np.abs((fpr + (1 - tpr)) / 2 - eer))]
        return eer, eer_threshold
    return eer


def parameter_selection(train_features, grid, clf, n_jobs, feature_net, device):
    skf = KFold(n_splits=5, shuffle=True, random_state=114514)
    grid_search = GridSearchCV(clf, grid, cv=skf, scoring=None, n_jobs=n_jobs)
    grid_search.fit(train_features, [0]*len(train_features))
    clf = grid_search.best_estimator_
    clf.eval()

    # feature_batch = torch.cat(train_features, dim=0)
    pos_scores = clf(train_features)
    # if isinstance(pos_scores, tuple):
    #     pos_scores = pos_scores[0]
    if isinstance(pos_scores, torch.Tensor):
        pos_scores = pos_scores.cpu()
    pos_scores = pos_scores.tolist()
    neg_scores = cal_neg_scores('/mnt/CapPalmAuth/dataset/public/agg', clf, feature_net, device)

    all_scores = pos_scores + neg_scores
    all_labels = [0]*len(pos_scores) + [1]*len(neg_scores)
    fpr, tpr, thresholds = calculate_fpr_tpr(all_labels, all_scores)
    _, thresh = calculate_eer(fpr, tpr, thresholds)

    return clf, thresh
