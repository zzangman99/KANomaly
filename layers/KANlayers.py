import torch
import torch.nn as nn
import numpy as np


class FKANLayer(nn.Module):
    def __init__(self, in_features, out_features, gridsize, add_bias=False):
        super(FKANLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.gridsize = gridsize
        self.add_bias = add_bias
        self.grid_norm_factor = (torch.arange(self.gridsize) + 1)**2
        self.fouriercoeffs = nn.Parameter(torch.randn(2, self.out_features, self.in_features, self.gridsize) /
                                          (np.sqrt(self.in_features) * self.grid_norm_factor))
        if self.add_bias:
            self.bias = nn.Parameter(torch.zeros(1, self.out_features))

    def forward(self, x):
        xshp = x.shape
        outshape = xshp[0:-1] + (self.out_features,)
        x = torch.reshape(x, (-1, self.in_features))
        k = torch.reshape(torch.arange(1, self.gridsize + 1, device=x.device), (1, 1, 1, self.gridsize))
        xrshp = torch.reshape(x, (x.shape[0], 1, x.shape[1], 1))

        c = torch.cos(k * xrshp)
        s = torch.sin(k * xrshp)
        c = torch.reshape(c, (1, x.shape[0], x.shape[1], self.gridsize))
        s = torch.reshape(s, (1, x.shape[0], x.shape[1], self.gridsize))
        y = torch.einsum("dbik,djik->bj", torch.concat([c, s], axis=0), self.fouriercoeffs)
        if self.add_bias:
            y += self.bias
        y = torch.reshape(y, outshape)
        return y
