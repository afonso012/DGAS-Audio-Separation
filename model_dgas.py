import torch
import torch.nn as nn
import torch.nn.functional as F

class DGASBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.LeakyReLU(0.1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if identity.shape == out.shape:
            out += identity
        return self.relu(out)

class DGAS_UNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder
        self.enc1 = DGASBlock(3, 32, dilation=1)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DGASBlock(32, 64, dilation=2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DGASBlock(64, 128, dilation=4)
        self.pool3 = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = DGASBlock(128, 256, dilation=8)
        
        # Decoder
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = DGASBlock(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = DGASBlock(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = DGASBlock(64, 32)
        
        # Head (MagMask, PhaseRes, NoiseMask, NoisePhase)
        self.final_conv = nn.Conv2d(32, 4, kernel_size=1)
        
    def forward(self, x):
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        e3 = self.enc3(p2)
        p3 = self.pool3(e3)
        
        b = self.bottleneck(p3)
        
        d3 = self.up3(b)
        if d3.shape != e3.shape: d3 = F.interpolate(d3, size=e3.shape[2:])
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        if d2.shape != e2.shape: d2 = F.interpolate(d2, size=e2.shape[2:])
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        if d1.shape != e1.shape: d1 = F.interpolate(d1, size=e1.shape[2:])
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        
        out = self.final_conv(d1)
        
        # Saídas (Masks 0-1, Phase -PI a +PI)
        mag_mask_vox = torch.sigmoid(out[:, 0:1, :, :])
        phase_res_vox = torch.tanh(out[:, 1:2, :, :]) * 3.14
        mag_mask_noise = torch.sigmoid(out[:, 2:3, :, :])
        phase_res_noise = torch.tanh(out[:, 3:4, :, :]) * 3.14
        
        return mag_mask_vox, phase_res_vox, mag_mask_noise, phase_res_noise