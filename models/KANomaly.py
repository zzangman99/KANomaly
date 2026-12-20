import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.KANlayers import FKANLayer
from einops import rearrange
from einops.layers.torch import Rearrange
from timm.layers import DropPath


class FKANBlock(nn.Module):
    def __init__(self, dim, in_features, out_features, gridsize, num_layers, drop):
        super().__init__()
        self.dim = dim
        self.in_features = in_features
        self.out_features = out_features
        self.gridsize = gridsize
        self.num_layers = num_layers
        self.drop = drop
        self.net = nn.Sequential()
        for _ in range(self.num_layers):
            self.net.append(
                FKANLayer(in_features=self.in_features,
                          out_features=self.out_features,
                          gridsize=self.gridsize,
                          add_bias=False)
            )

        self.net.append(DropPath(self.drop))

    def forward(self, x):
        x = torch.transpose(x, self.dim, -1)
        x = self.net(x) + x
        x = torch.transpose(x, self.dim, -1)
        return x


class FKANMixerEncoder(nn.Module):
    def __init__(self, win_size, num_chn, patch_size, gridsize, num_layers, norm, drop):
        super().__init__()
        self.win_size = win_size
        self.num_chn = num_chn
        self.patch_size = patch_size
        self.patch_num = win_size // patch_size
        self.gridsize = gridsize
        self.num_layers = num_layers
        self.drop = drop

        self.net = nn.Sequential()

        channel_kan_block = FKANBlock(1, self.num_chn, self.num_chn, self.gridsize, self.num_layers, self.drop)

        patch_kan_block = FKANBlock(2, self.patch_num, self.patch_num, self.gridsize, self.num_layers, self.drop)

        temporal_kan_block = FKANBlock(3, self.patch_size, self.patch_size, self.gridsize, self.num_layers, self.drop)

        projection = nn.Linear(self.patch_size, 1)

        if norm == 'BN':
            channel_norm = nn.BatchNorm2d(self.num_chn)
            patch_norm = nn.BatchNorm2d(self.num_chn)
            temporal_norm = nn.BatchNorm2d(self.num_chn)
        elif norm == 'IN':
            channel_norm = nn.InstanceNorm2d(self.num_chn)
            patch_norm = nn.InstanceNorm2d(self.num_chn)
            temporal_norm = nn.InstanceNorm2d(self.num_chn)
        elif norm == 'LN':
            channel_norm = nn.LayerNorm(self.patch_size)
            patch_norm = nn.LayerNorm(self.patch_size)
            temporal_norm = nn.LayerNorm(self.patch_size)

        self.net.append(Rearrange("b c (l1 l2) -> b c l1 l2", l2=patch_size))
        self.net.append(channel_norm)
        self.net.append(channel_kan_block)
        self.net.append(patch_norm)
        self.net.append(patch_kan_block)
        self.net.append(temporal_norm)
        self.net.append(temporal_kan_block)
        self.net.append(projection)
        self.net.append(Rearrange("b c l1 1 -> b c l1"))

    def forward(self, x):
        return self.net(x)


class FKANMixerDecoder(nn.Module):
    def __init__(self, win_size, num_chn, patch_size, gridsize, num_layers, norm, drop):
        super().__init__()
        self.win_size = win_size
        self.num_chn = num_chn
        self.patch_size = patch_size
        self.patch_num = win_size // patch_size
        self.gridsize = gridsize
        self.num_layers = num_layers
        self.drop = drop

        self.net = nn.Sequential()

        channel_kan_block = FKANBlock(1, self.num_chn, self.num_chn, self.gridsize, self.num_layers, self.drop)

        patch_kan_block = FKANBlock(2, self.patch_num, self.patch_num, self.gridsize, self.num_layers, self.drop)

        temporal_kan_block = FKANBlock(3, self.patch_size, self.patch_size, self.gridsize, self.num_layers, self.drop)

        projection = nn.Linear(1, self.patch_size)

        if norm == 'BN':
            temporal_norm = nn.BatchNorm2d(self.num_chn)
            patch_norm = nn.BatchNorm2d(self.num_chn)
            channel_norm = nn.BatchNorm2d(self.num_chn)
        elif norm == 'IN':
            temporal_norm = nn.InstanceNorm2d(self.num_chn)
            patch_norm = nn.InstanceNorm2d(self.num_chn)
            channel_norm = nn.InstanceNorm2d(self.num_chn)
        elif norm == 'LN':
            temporal_norm = nn.LayerNorm(self.patch_size)
            patch_norm = nn.LayerNorm(self.patch_size)
            channel_norm = nn.LayerNorm(self.patch_size)

        self.net.append(Rearrange("b c l1 -> b c l1 1"))
        self.net.append(projection)
        self.net.append(temporal_norm)
        self.net.append(temporal_kan_block)
        self.net.append(patch_norm)
        self.net.append(patch_kan_block)
        self.net.append(channel_norm)
        self.net.append(channel_kan_block)
        self.net.append(Rearrange("b c l1 l2 -> b c (l1 l2)"))

    def forward(self, x):
        return self.net(x)


class KANomalyBackbone(nn.Module):
    def __init__(self, win_size, num_chn, patch_sizes, gridsize, num_layers, norm, drop):
        super().__init__()
        self.win_size = win_size
        self.num_chn = num_chn
        self.patch_sizes = patch_sizes
        self.gridsize = gridsize
        self.num_layers = num_layers
        self.norm = norm
        self.drop = drop
        self.fkan_mixer_encoders = nn.ModuleList()
        self.fkan_mixer_decoders = nn.ModuleList()
        self.paddings = []
        for i, patch_size in enumerate(patch_sizes):
            res = win_size % patch_size
            padding = (patch_size - res) % patch_size
            self.paddings.append(padding)
            padded_len = win_size + padding
            self.fkan_mixer_encoders.append(
                FKANMixerEncoder(padded_len, num_chn, patch_size, gridsize, num_layers, norm, drop))
            self.fkan_mixer_decoders.append(
                FKANMixerDecoder(padded_len, num_chn, patch_size, gridsize, num_layers, norm, drop))

    def forward(self, x):
        x = rearrange(x, "b l c -> b c l")
        for i in range(len(self.patch_sizes)):
            x_in = x
            x_in = F.pad(x_in, (self.paddings[i], 0), "constant", 0)
            Z = self.fkan_mixer_encoders[i](x_in)
            comp = self.fkan_mixer_decoders[i](Z)[:, :, self.paddings[i]:]
            x = comp + x
        return x.permute(0,2,1)


class DataEmbedding(nn.Module):
    def __init__(self, c_in, d_model, dropout=0.0, max_len=5000):
        super().__init__()
        self.value_embedding = nn.Conv1d(
            c_in, d_model, kernel_size=3, padding=1,
            padding_mode="circular", bias=False,
        )
        nn.init.kaiming_normal_(
            self.value_embedding.weight, mode="fan_in", nonlinearity="leaky_relu"
        )
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        frequency = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(position * frequency)
        encoding[:, 1::2] = torch.cos(position * frequency[:d_model // 2])
        self.register_buffer("position_embedding", encoding.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        value = self.value_embedding(x.transpose(1, 2)).transpose(1, 2)
        return self.dropout(value + self.position_embedding[:, :x.size(1)])


class KANomaly(nn.Module):
    def __init__(self, win_size, num_chn, patch_sizes, gridsize, num_layers,
                 norm, drop, d_model=32, embedding_dropout=0.0):
        super().__init__()
        if not isinstance(d_model, int) or isinstance(d_model, bool) or d_model < 1:
            raise ValueError("d_model must be a positive integer")
        self.win_size = win_size
        self.num_chn = num_chn
        self.d_model = d_model
        self.embedding = DataEmbedding(
            num_chn, d_model, embedding_dropout, max_len=max(5000, win_size)
        )
        self.backbone = KANomalyBackbone(
            win_size=win_size, num_chn=d_model, patch_sizes=patch_sizes,
            gridsize=gridsize, num_layers=num_layers, norm=norm, drop=drop,
        )
        self.projection = nn.Linear(d_model, num_chn, bias=True)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.win_size, self.num_chn):
            raise ValueError(
                f"Expected [batch, {self.win_size}, {self.num_chn}], got {tuple(x.shape)}"
            )
        return self.projection(self.backbone(self.embedding(x)))
