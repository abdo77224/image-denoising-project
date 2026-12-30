"""DCANet : réimplémentation AWGN fondée sur le tableau 1 et le dépôt officiel."""
import torch
from torch import nn
from torch.nn import functional as F
from .common import conv, validate_input, pad_input

DILATIONS=(1,2,3,4,5,6,7,8,7,6,5,4,3,2,1,1)

def cbr(i,o,d=1):
    return nn.Sequential(conv(i,o,d=d),nn.BatchNorm2d(o),nn.ReLU())

class NoiseEstimator(nn.Module):
    def __init__(self,in_ch,c):
        super().__init__()
        self.net=nn.Sequential(conv(in_ch,c),nn.ReLU(),
            *[cbr(c,c) for _ in range(5)],conv(c,in_ch),nn.Tanh())

    def forward(self,y):
        return self.net(y)

class SCAM(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.pre=nn.Sequential(conv(c,c),nn.PReLU(),conv(c,c))
        self.spatial=nn.Sequential(conv(2,1,5,bias=False),nn.BatchNorm2d(1),nn.ReLU(),nn.Sigmoid())
        r=max(1,c//8)
        self.channel=nn.Sequential(nn.AdaptiveAvgPool2d(1),conv(c,r,1),nn.ReLU(),
                                   conv(r,c,1),nn.Sigmoid())
        self.fuse=conv(2*c,c,1)

    def forward(self,x):
        f=self.pre(x)
        stats=torch.cat((f.amax(1,keepdim=True),f.mean(1,keepdim=True)),1)
        return x+self.fuse(torch.cat((f*self.spatial(stats),f*self.channel(f)),1))

class UBranch(nn.Module):
    def __init__(self,c,out_ch):
        super().__init__()
        def block(n):
            return nn.Sequential(*[cbr(c,c) for _ in range(n)])
        # 4 + 3 + 2 + 3 + 3 + sortie = 16 convolutions.
        self.e1=block(4); self.e2=block(3); self.mid=block(2)
        self.d2=block(3); self.d1=block(3)
        self.tail=conv(c,out_ch)

    def forward(self,x):
        a=self.e1(x)
        b=self.e2(F.max_pool2d(a,2))
        m=self.mid(F.max_pool2d(b,2))
        up=lambda value,ref: F.interpolate(value,size=ref.shape[-2:],mode="bilinear",align_corners=True)
        u=self.d2(up(m,b)+b)
        return self.tail(self.d1(up(u,a)+a))

class DBranch(nn.Module):
    def __init__(self,c,out_ch):
        super().__init__()
        self.layers=nn.ModuleList(cbr(c,c,d) for d in DILATIONS[:-1])
        self.tail=conv(c,out_ch,d=DILATIONS[-1])

    def forward(self,x):
        states=[]
        for i,layer in enumerate(self.layers):
            # A partir de la 10e convolution : sauts avant la convolution.
            if i>=9:
                x=x+states[15-i]
            x=layer(x)
            states.append(x)
        return self.tail(x+states[0])

class DCANet(nn.Module):
    def __init__(self,in_ch=1,c=64):
        super().__init__()
        self.in_ch=in_ch
        self.est=NoiseEstimator(in_ch,c)
        self.head=conv(2*in_ch,c)
        self.scam=SCAM(c)
        self.upper=UBranch(c,in_ch)
        self.lower=DBranch(c,in_ch)
        self.fuse=conv(2*in_ch,in_ch)

    def forward(self,y):
        validate_input(y,self.in_ch)
        h,w=y.shape[-2:]
        # Minimum 8 : BatchNorm du niveau profond reste valide même pour N=1.
        z=pad_input(y,4,8)
        f=self.scam(self.head(torch.cat((z,self.est(z)),1)))
        out=z+self.fuse(torch.cat((z+self.upper(f),z+self.lower(f)),1))
        return out[...,:h,:w]
