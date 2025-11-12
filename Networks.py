import torch
from torch import nn
import torch.optim as optim
import torch.nn.functional as F
class Base_Network(nn.Module):
    def __init__(self,n_channels):
        super(Base_Network, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(64, n_channels, kernel_size=3, padding=1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = F.sigmoid(self.conv5(x))
        return x

class PAIRLIE(nn.Module):
    def __init__(self):
        super(PAIRLIE, self).__init__()
        self.P = Base_Network(3)
        self.R = Base_Network(3)
        self.L = Base_Network(1)
    def forward(self, x):
        p = self.P(x)
        l = self.L(p)
        r = self.R(p)
        return p,l,r