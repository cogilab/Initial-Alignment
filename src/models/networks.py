import torch.nn as nn

from .custom_layer import Linear
from .custom_layer import Conv2d


class LinearNetwork(nn.Module):
    def __init__(self, in_features, num_layers, num_hidden_list, mode, w_seed=-1, b_seed=-1):
        super(LinearNetwork, self).__init__()
        self.in_features = in_features
        self.num_layers = num_layers
        self.num_hidden_list = num_hidden_list
        self.mode = mode

        self.linear = [Linear(self.in_features, self.num_hidden_list[0], True, self.mode, 0, w_seed, b_seed)]
        self.relu = [nn.ReLU()]

        for idx in range(self.num_layers - 1):
            self.linear.append(Linear(self.num_hidden_list[idx], self.num_hidden_list[idx + 1], True, mode, idx+1, w_seed, b_seed))
            self.relu.append(nn.ReLU())
        self.linear = nn.ModuleList(self.linear)
        self.relu = nn.ModuleList(self.relu)

    def forward(self, x):
        x = x.view(-1, self.in_features)
        for idx in range(self.num_layers - 1):
            x = self.linear[idx](x)
            x = self.relu[idx](x)
        x = self.linear[-1](x)
        return x


class LeNet(nn.Module):
    def __init__(self, mode, w_seed=-1, b_seed=-1):
        super(LeNet, self).__init__()
        self.mode = mode

        self.feature = nn.Sequential(
            #1
            Conv2d(3, 6, True, self.mode, layer=0, kernel_size=5, stride=1, padding=2, w_seed=w_seed, b_seed=b_seed),
            nn.BatchNorm2d(6),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            #2
            Conv2d(6, 16, True, self.mode, layer=1, kernel_size=5, stride=1, padding=0, w_seed=w_seed, b_seed=b_seed),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

        self.classifier = nn.Sequential(
            Linear(16 * 6 * 6, 120, True, self.mode, layer=0, w_seed=w_seed, b_seed=b_seed),
            nn.Tanh(),
            Linear(120, 84, True, self.mode, layer=1, w_seed=w_seed, b_seed=b_seed),
            nn.Tanh(),
            Linear(84, 10, True, self.mode, layer=2, w_seed=w_seed, b_seed=b_seed)
        )

    def forward(self, x):
        x = self.feature(x)         # Convolutional layers
        x = x.flatten(1)
        x = self.classifier(x)      # Linear layers
        return x


class AlexNet(nn.Module):
    def __init__(self, mode, w_seed=-1, b_seed=-1):
        super(AlexNet, self).__init__()
        self.mode = mode

        self.feature = nn.Sequential(
            #1
            Conv2d(3, 64, True, self.mode, layer=0, kernel_size=3, stride=1, padding=1, w_seed=w_seed, b_seed=b_seed),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            #2
            Conv2d(64, 192, True, self.mode, layer=1, kernel_size=5, stride=1, padding=2, w_seed=w_seed, b_seed=b_seed),
            nn.BatchNorm2d(192),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            #3
            Conv2d(192, 384, True, self.mode, layer=2, kernel_size=3, stride=1, padding=1, w_seed=w_seed, b_seed=b_seed),
            nn.BatchNorm2d(384),
            nn.ReLU(),

            #4
            Conv2d(384, 256, True, self.mode, layer=3, kernel_size=3, stride=1, padding=1, w_seed=w_seed, b_seed=b_seed),
            nn.BatchNorm2d(256),
            nn.ReLU(),

            #5
            Conv2d(256, 256, True, self.mode, layer=4, kernel_size=3, stride=1, padding=1, w_seed=w_seed, b_seed=b_seed),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

        self.classifier = nn.Sequential(
            Linear(256 * 4 * 4, 4096, True, self.mode, layer=0, w_seed=w_seed, b_seed=b_seed),
            nn.BatchNorm1d(4096),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            
            Linear(4096, 4096, True, self.mode, layer=1, w_seed=w_seed, b_seed=b_seed),
            nn.BatchNorm1d(4096),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            
            Linear(4096, 1000, True, self.mode, layer=2, w_seed=w_seed, b_seed=b_seed)
        )

    def forward(self,x):
        x = self.feature(x)         # Convolutional layers
        x = x.flatten(1)
        x = self.classifier(x)      # Linear layers
        return x
    

# class ResNet(nn.Module):
