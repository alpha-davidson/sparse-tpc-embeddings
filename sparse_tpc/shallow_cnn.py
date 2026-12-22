"""Shallow sparse CNN, used to check how much the results depend on ResNet14.

Three strided convolutions followed by global max pooling. It has the same
voxel input, weight initialization and 512-dimensional embedding as ResNet14,
but no residual blocks or dropout, and it downsamples each axis by 8
instead of 192.
"""

import torch.nn as nn
import MinkowskiEngine as ME


def _conv(in_channels, out_channels):
    conv = ME.MinkowskiConvolution(in_channels, out_channels, kernel_size=3, stride=2, dimension=3)
    ME.utils.kaiming_normal_(conv.kernel, mode="fan_out", nonlinearity="relu")
    return nn.Sequential(conv, ME.MinkowskiBatchNorm(out_channels), ME.MinkowskiReLU())


class ShallowCNN(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.convs = nn.Sequential(_conv(in_channels, 64), _conv(64, 128), _conv(128, 512))
        self.glob_pool = ME.MinkowskiGlobalMaxPooling()
        self.final = ME.MinkowskiLinear(512, out_channels)

    def embed(self, x: ME.SparseTensor):
        """Return the pooled 512-dimensional embedding (one row per event)."""
        return self.glob_pool(self.convs(x))

    def forward(self, x: ME.SparseTensor):
        return self.final(self.embed(x))
