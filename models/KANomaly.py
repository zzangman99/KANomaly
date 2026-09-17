import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.KANlayers import FKANLayer
from einops import rearrange
from einops.layers.torch import Rearrange
from timm.models.layers import DropPath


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


class KANomaly(nn.Module):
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