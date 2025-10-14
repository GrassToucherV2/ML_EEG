import torch
import torch.nn as nn
import torch.nn.functional as F

class ShallowConvNet(nn.Module):
    def __init__(self, in_channels, input_time_length, n_classes):
        super().__init__()

        # self.temporal_conv = nn.Conv2d(1, 40, kernel_size=(1, 25), bias=False)
        self.temporal_conv = nn.Conv2d(1, 60, kernel_size=(1, 15), bias=False)
        # self.spatial_conv  = nn.Conv2d(40, 40, kernel_size=(in_channels, 1), bias=False)
        self.spatial_conv  = nn.Conv2d(60, 40, kernel_size=(in_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(40)

        self.pool = nn.AvgPool2d(kernel_size=(1, 35), stride=(1, 7))
        # self.pool = nn.AvgPool2d(kernel_size=(1, 15), stride=(1, 5))
        # self.pool = nn.AvgPool2d(kernel_size=(1, 7), stride=(1, 3))
        # self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.log = lambda x: torch.log(torch.clamp(x, min=1e-6))
        self.dropout = nn.Dropout(p=0.5)

        dummy_input = torch.zeros(1, 1, in_channels, input_time_length)
        with torch.no_grad():
            x = self.temporal_conv(dummy_input)
            x = self.spatial_conv(x)
            x = self.bn(x)
            x = x ** 2
            x = self.pool(x)
            x = self.log(x)
            self.flattened_dim = x.shape[1] * x.shape[2] * x.shape[3]

        self.classifier = nn.Linear(self.flattened_dim, n_classes)

    def forward(self, x):
        x = self.temporal_conv(x)
        x = self.spatial_conv(x)
        x = self.bn(x)
        x = x ** 2
        x = self.pool(x)
        x = self.log(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)
