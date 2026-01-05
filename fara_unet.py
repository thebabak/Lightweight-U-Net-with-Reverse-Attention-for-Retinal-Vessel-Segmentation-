import torch
import torch.nn as nn
import torch.nn.functional as F

class FrequencyBranch(nn.Module):
    """Lightweight frequency extractor using Sobel and Laplacian filters."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Fixed filters: Sobel X, Sobel Y, Laplacian
        self.sobel_x = nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False)
        self.sobel_y = nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False)
        self.laplacian = nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False)
        # Initialize fixed filters
        sobel_x = torch.tensor([[[-1,0,1],[-2,0,2],[-1,0,1]]], dtype=torch.float32)
        sobel_y = torch.tensor([[[-1,-2,-1],[0,0,0],[1,2,1]]], dtype=torch.float32)
        laplacian = torch.tensor([[[0,1,0],[1,-4,1],[0,1,0]]], dtype=torch.float32)
        for i in range(in_channels):
            self.sobel_x.weight.data[i,i] = sobel_x
            self.sobel_y.weight.data[i,i] = sobel_y
            self.laplacian.weight.data[i,i] = laplacian
        for p in self.sobel_x.parameters(): p.requires_grad = False
        for p in self.sobel_y.parameters(): p.requires_grad = False
        for p in self.laplacian.parameters(): p.requires_grad = False
        # After concatenation, channel count is 3*in_channels
        self.conv1 = nn.Conv2d(3*in_channels, out_channels, 1)
    def forward(self, x):
        sx = self.sobel_x(x)
        sy = self.sobel_y(x)
        lap = self.laplacian(x)
        freq = torch.cat([sx, sy, lap], dim=1)
        freq = self.conv1(freq)
        return freq

class ReverseAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, 1)
    def forward(self, x, freq, uncertainty=None):
        # Upsample/interpolate freq to match x spatial size if needed
        if freq.shape[2:] != x.shape[2:]:
            freq = F.interpolate(freq, size=x.shape[2:], mode='bilinear', align_corners=False)
        mask = torch.sigmoid(self.conv(x + freq))
        rev_mask = 1 - mask
        if uncertainty is not None:
            rev_mask = rev_mask * uncertainty
        return rev_mask * x

class FARA_UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_channels=32):
        super().__init__()
        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(),
            nn.Dropout2d(0.1))
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels*2, 3, padding=1),
            nn.BatchNorm2d(base_channels*2),
            nn.ReLU(),
            nn.Conv2d(base_channels*2, base_channels*2, 3, padding=1),
            nn.BatchNorm2d(base_channels*2),
            nn.ReLU(),
            nn.Dropout2d(0.2))
        self.pool2 = nn.MaxPool2d(2)
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels*2, base_channels*4, 3, padding=1),
            nn.BatchNorm2d(base_channels*4),
            nn.ReLU(),
            nn.Conv2d(base_channels*4, base_channels*4, 3, padding=1),
            nn.BatchNorm2d(base_channels*4),
            nn.ReLU(),
            nn.Dropout2d(0.3))
        # Frequency branch (produce features for each decoder stage)
        self.freq_branch = FrequencyBranch(base_channels*4, base_channels*4)
        self.freq2 = nn.Conv2d(base_channels*4, base_channels*2, 1)
        self.freq1 = nn.Conv2d(base_channels*4, base_channels, 1)
        # Decoder
        self.up2 = nn.ConvTranspose2d(base_channels*4, base_channels*2, 2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(base_channels*4, base_channels*2, 3, padding=1), nn.ReLU(),
            nn.Conv2d(base_channels*2, base_channels*2, 3, padding=1), nn.ReLU())
        self.up1 = nn.ConvTranspose2d(base_channels*2, base_channels, 2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(base_channels*2, base_channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(base_channels, base_channels, 3, padding=1), nn.ReLU())
        # Reverse Attention
        self.ra2 = ReverseAttention(base_channels*2)
        self.ra1 = ReverseAttention(base_channels)
        # Output
        self.out_conv = nn.Conv2d(base_channels, out_channels, 1)
    def forward(self, x, uncertainty=None):
        # Encoder
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        # Bottleneck
        b = self.bottleneck(p2)
        freq = self.freq_branch(b)
        # Decoder
        u2 = self.up2(b)
        d2 = torch.cat([u2, e2], dim=1)
        d2 = self.dec2(d2)
        freq2 = self.freq2(freq)
        d2_ra = self.ra2(d2, freq2, uncertainty)
        u1 = self.up1(d2_ra)
        d1 = torch.cat([u1, e1], dim=1)
        d1 = self.dec1(d1)
        freq1 = self.freq1(freq)
        d1_ra = self.ra1(d1, freq1, uncertainty)
        out = self.out_conv(d1_ra)
        return torch.sigmoid(out)

# Example usage:
if __name__ == "__main__":
    model = FARA_UNet(in_channels=1, out_channels=1, base_channels=16)
    x = torch.randn(1, 1, 128, 128)
    uncertainty = torch.rand(1, 1, 128, 128)  # Optional
    y = model(x, uncertainty)
    print(y.shape)
