"""The CNN used for MNIST. Shared by the notebook and app.py."""
import torch.nn as nn
import torch.nn.functional as F


class ConvolutionalNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 3, 1)
        self.conv2 = nn.Conv2d(6, 16, 3, 1)
        # fully connected layers
        self.fc1 = nn.Linear(5 * 5 * 16, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, X):
        X = F.relu(self.conv1(X))   # 28x28 -> 26x26
        X = F.max_pool2d(X, 2, 2)   # -> 13x13
        X = F.relu(self.conv2(X))   # -> 11x11
        X = F.max_pool2d(X, 2, 2)   # -> 5x5

        X = X.view(-1, 16 * 5 * 5)  # flatten

        X = F.relu(self.fc1(X))
        X = F.relu(self.fc2(X))
        X = self.fc3(X)

        # log-probabilities: use NLLLoss for training, .exp() for probabilities
        return F.log_softmax(X, dim=1)
