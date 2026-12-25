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
from Utils.Resources import DEFAULT_PATHS
from Utils.Scores import score_vector


@torch.no_grad()
def cal_neg_scores(dataset_path, clf, feature_net, device):
    dataset = MultiFolder({'0': dataset_path}, transform=transform_val())
    model = nn.Sequential(feature_net, clf).to(device).eval()
    dataloader = DataLoader(dataset, batch_size=128, shuffle=False)

    neg_scores = []
    for inputs, _ in dataloader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        neg_scores.extend(score_vector(outputs, expected=len(inputs)).tolist())
    return neg_scores


def calculate_fpr_tpr(y_true, y_score, pos_label=0) -> tuple:
    """Label 0 is the enrolled user. ROC accepts scores >= each threshold."""
    fpr, tpr, thresholds = metrics.roc_curve(y_true, y_score, pos_label=pos_label, drop_intermediate=False)
    return fpr, tpr, thresholds


def calculate_eer(fpr, tpr, thresholds: Optional[list] = None):
    # Calculate EER
    eer = optimize.brentq(lambda x: 1. - x - interpolate.interp1d(fpr, tpr)(x), 0., 1.)
    if thresholds is not None:
        # Use the closest attainable FPR/FNR crossing. Exclude the ROC
        # sentinel, and prefer the higher threshold when distances tie.
        indices = np.flatnonzero(np.isfinite(thresholds))
        if not indices.size:
            raise ValueError("No finite ROC threshold")
        delta = np.abs(fpr - (1 - tpr))
        return eer, float(thresholds[indices[np.argmin(delta[indices])]])
    return eer


def parameter_selection(train_features, grid, clf, n_jobs, feature_net, device,
                        *, negative_root=DEFAULT_PATHS.negative_root):
    skf = KFold(n_splits=5, shuffle=True, random_state=114514)
    grid_search = GridSearchCV(clf, grid, cv=skf, scoring=None, n_jobs=n_jobs)
    grid_search.fit(train_features, [0]*len(train_features))
    clf = grid_search.best_estimator_
    clf.eval()

    pos_scores = score_vector(clf.predict(train_features), expected=len(train_features)).tolist()
    neg_scores = cal_neg_scores(negative_root, clf, feature_net, device)

    all_scores = pos_scores + neg_scores
    all_labels = [0]*len(pos_scores) + [1]*len(neg_scores)
    fpr, tpr, thresholds = calculate_fpr_tpr(all_labels, all_scores)
    _, thresh = calculate_eer(fpr, tpr, thresholds)

    return clf, thresh
