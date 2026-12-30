"""DRANet : réimplémentation indépendante, alignée sur le code AWGN officiel.
Source : WenCongWu/DRANet, gaussian_denoising/models/network.py.
Les noms des paramètres ne sont pas ceux du dépôt officiel.
"""
from torch import cat, sigmoid
from torch import nn
from torch.nn import functional as F
from .common import conv, validate_input, pad_input

class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.filter = conv(2, 1, 5, bias=False)

    def forward(self, x):
        stats = cat((x.amax(1, keepdim=True), x.mean(1, keepdim=True)), 1)
        return x * sigmoid(F.relu(self.filter(stats)))

class ChannelAttention(nn.Module):
    def __init__(self, c, bias=True):
        super().__init__()
        reduced = max(1, c//8)
        self.weights = nn.Sequential(nn.AdaptiveAvgPool2d(1),
            conv(c, reduced, 1, bias=bias), nn.ReLU(),
            conv(reduced, c, 1, bias=bias), nn.Sigmoid())

    def forward(self, x):
        return x * self.weights(x)

class RAB(nn.Module):
    def __init__(self, c, bias=True):
        super().__init__()
        # Les quatre appels partagent les deux convolutions.
        self.residual = nn.Sequential(conv(c,c,bias=bias), nn.ReLU(), conv(c,c,bias=bias))
        self.attention = SpatialAttention()

    def forward(self, x):
        a = x + self.residual(x)
        b = a + self.residual(a)
        c = b + self.residual(b) + a
        d = c + self.residual(c)
        return x + self.attention(d + x)

class HDRAB(nn.Module):
    DILATIONS = (1,2,3,4,3,2,1,1)
    def __init__(self, c, bias=True):
        super().__init__()
        self.layers = nn.ModuleList(conv(c,c,d=d,bias=bias) for d in self.DILATIONS)
        self.attention = ChannelAttention(c, bias)

    def forward(self, x):
        k = self.layers
        a = k[0](x)
        b = k[1](F.relu(a)) + x
        c = k[2](b)
        d = k[3](F.relu(c)) + b
        e = k[4](d)
        f = k[5](F.relu(e) + c) + d
        g = k[6](f + b)
        h = k[7](F.relu(g) + a) + f
        return x + self.attention(h)

class DRANet(nn.Module):
    def __init__(self, in_ch=1, c=128, bias=True):
        super().__init__()
        self.in_ch = in_ch
        self.head = conv(in_ch,c,bias=bias)
        # Un seul exemplaire par bloc, appelé cinq fois.
        self.rab = RAB(c,bias)
        self.hdrab = HDRAB(c,bias)
        self.down = nn.Conv2d(c,c,2,2,bias=bias)
        self.up = nn.ConvTranspose2d(c,c,2,2,bias=bias)
        self.tail = conv(c,in_ch,bias=bias)
        self.fuse = conv(2*in_ch,in_ch,bias=bias)

    def forward(self, y):
        validate_input(y,self.in_ch)
        h,w = y.shape[-2:]
        z = pad_input(y,4)
        f = self.head(z)
        a = self.rab(f)
        b = self.rab(self.down(a))
        m = self.rab(self.down(b))
        u = self.rab(self.up(m)+b)
        u = self.rab(self.up(u)+a)
        upper = z - self.tail(u+f)
        a = self.hdrab(f)
        b = self.hdrab(a)
        m = self.hdrab(b)
        u = self.hdrab(m+b)
        u = self.hdrab(u+a)
        lower = z - self.tail(u+f)
        return (z-self.fuse(cat((upper,lower),1)))[...,:h,:w]
