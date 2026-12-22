from abc import ABCMeta, abstractmethod
import numpy as np
from sklearn.base import BaseEstimator
import torch
import torch.nn as nn
from torch.autograd import Variable
from torch.utils.data import DataLoader
from sklearn.svm import OneClassSVM


class OneClassClassifier(nn.Module, BaseEstimator, metaclass=ABCMeta):
    def __init__(self):
        super(OneClassClassifier, self).__init__()
        self.clf = None
        
    def predict(self, X, y=None):
        """Predict. Actually call `forward` to implement.
        
        :param X: input data
        :param y: labels
        :return: prediction result
        """
        with torch.no_grad():
            scores = self(X)
        return scores

    @abstractmethod
    def fit(self, X, y=None):
        """Initiate a classifier and fit it with X, y is set to be None by default.
        `self.clf` is set to None by default, it needs to be instantiated
        as a certain classifier before calling this method.

        :param X: training data
        :param y: labels, default=None
        :return: self
        """
        self.clf.fit(X)
        return self

    @abstractmethod
    def forward(self, x):
        """Forward propagation.

        :param x: input data
        :return: prediction result
        """
        if self.clf is None:
            raise AttributeError("clf is not defined. Please fit the model first.")

    @abstractmethod
    def score(self, X, y, sample_weight=None):
        """To evaluate the classifier.

        :param X: test data
        :param y: labels
        :param sample_weight: array-like of shape (n_samples,), default=None Sample weights.
        :return:
        """
        self.eval()
        y_scores = self(X)

        if isinstance(y_scores, torch.Tensor):
            mean = torch.mean(y_scores)
            std = torch.std(y_scores)
            minimum = torch.min(y_scores)
            recall = torch.sum(y_scores >= ((mean + minimum) / 2)) / len(y_scores)
        else:
            mean = np.mean(y_scores)
            std = np.std(y_scores)
            minimum = np.min(y_scores)
            recall = np.sum(y_scores >= ((mean + minimum) / 2)) / len(y_scores)

        return 2 * recall / (std + 1e-38)


class SVMOneClassClassifier(OneClassClassifier):
    def __init__(self, kernel='rbf', degree=3, gamma='scale', nu=0.5):
        super(SVMOneClassClassifier, self).__init__()
        self.kernel = kernel
        self.degree = degree
        self.gamma = gamma
        self.nu = nu

    def fit(self, X, y=None):
        self.clf = OneClassSVM(kernel=self.kernel, degree=self.degree, gamma=self.gamma, nu=self.nu)
        return super(SVMOneClassClassifier, self).fit(X, y)

    def forward(self, x):
        super(SVMOneClassClassifier, self).forward(x)
        if isinstance(x, torch.Tensor):
            x = x.view(x.size(0), -1).cpu().detach().numpy()
        scores = self.clf.decision_function(x)
        return scores

    def score(self, X, y, sample_weight=None):
        return super(SVMOneClassClassifier, self).score(X, y, sample_weight)


class VAEOneClassClassifier(OneClassClassifier):
    def __init__(self, in_chans, device, hidden_size=128, batch_size=4, lr=2e-4, epochs=70):
        super(VAEOneClassClassifier, self).__init__()
        self.in_chans = in_chans
        self.hidden_size = hidden_size
        self.batch_size = batch_size
        self.lr = lr
        self.epochs = epochs
        self.device = device

    def fit(self, X, y=None):
        self.clf = VAE(self.in_chans, self.hidden_size).to(self.device)
        train_loader = DataLoader(X, batch_size=self.batch_size, shuffle=True,)
                                  # pin_memory=True, pin_memory_device=self.device.type)
        optimizer = torch.optim.AdamW(self.clf.parameters(), lr=self.lr)

        best_loss = float('inf')
        best_model = None

        # logger = logging.getLogger('train_AE')
        # logger.info(f'{self.hidden_size} {self.batch_size} {self.lr} {self.epochs} starts training.')
        for epoch in range(self.epochs):
            train_loss = 0.0
            for i, data in enumerate(train_loader):
                x = Variable(data.to(self.device))

                optimizer.zero_grad()

                x_recon, mean, log_var = self.clf(x)
                loss = VAE.loss_function(x, x_recon, mean, log_var)
                loss.backward()
                optimizer.step()
                train_loss += loss.data.item()

            train_loss /= len(X)

            # logger.info(f"[Epoch {epoch + 1:3d}] Train Loss: {train_loss:.5f}")

            if abs(train_loss) < best_loss:
                best_loss = abs(train_loss)
                best_model = self.clf

        self.clf = best_model
        return self

    def forward(self, x):
        super(VAEOneClassClassifier, self).forward(x)
        if not isinstance(x, torch.Tensor):
            if isinstance(x, list):
                x = torch.stack(x)
            else:
                x = torch.tensor(x)
        self.clf.to(self.device)
        self.clf.eval()
        with torch.no_grad():
            x = x.to(self.device)
            x_recon, _, __ = self.clf(x)
            recon_loss = nn.functional.mse_loss(x_recon, x, reduction='none')
            recon_loss = recon_loss.mean(dim=1)
        # Lower scores mean more possible to be positive
        # Take negative to ensure higher scores are more positive
        return -(recon_loss.view(-1))

    def score(self, X, y, sample_weight=None):
        return super(VAEOneClassClassifier, self).score(X, y, sample_weight)
    

class VAE(nn.Module):
    def __init__(self, input_size, hidden_size=128, latent_size=128):
        """构造变分自编码器

        :param input_size: 输入通道数
        """
        super(VAE, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.latent_size = latent_size

        # 编码器网络
        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        # 解码器网络
        self.decoder = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, input_size),
        )

        # 潜在变量的均值和标准差
        self.mean = nn.Linear(hidden_size, latent_size)
        self.log_var = nn.Linear(hidden_size, latent_size)

    def encode(self, x):
        h = self.encoder(x)
        mean = self.mean(h)
        log_var = self.log_var(h)
        return mean, log_var

    def sample(self, mean, log_var):
        """从预测分布中采样

        :param mean: 预测分布期望
        :param log_var: 预测分布方差
        :return: 从预测分布中随机采样的结果
        """
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        z = mean + eps * std
        return z

    def forward(self, x):
        mean, log_var = self.encode(x)
        z = self.sample(mean, log_var)
        x_hat = self.decoder(z)
        return x_hat, mean, log_var

    @staticmethod
    def loss_function(x, x_hat, mean, log_var, use_mse=True):
        """Calculate loss of VAE

        :param x: original vector
        :param x_hat: reconstructed vector
        :param mean: mean of predicted distribution
        :param log_var: variation of predicted distribution
        :param use_mse: whether mse or bce is used as loss function, mse is used by default
        :return: total loss
        """
        criterion = nn.MSELoss(reduction='sum') if use_mse else nn.BCELoss(reduction='sum')
        recon_loss = criterion(x_hat, x) if use_mse else criterion(torch.sigmoid(x_hat), torch.sigmoid(x))
        kld_loss = -0.5 * torch.sum(1 + log_var - mean.pow(2) - log_var.exp())

        return recon_loss + kld_loss
    