"""Independent architectural ablations of the existing pretrained ConvNeXt-T UPerNet.
Input B,3,H,W; train outputs (main,aux) B,1,H,W; eval outputs main only.
"""
import torch
from torch import nn
import torch.nn.functional as F
from src.models.convnext_upernet import ConvNeXtUPerNet
VARIANTS=('vanilla','modified_a','modified_b','modified_c')

class HighResolutionFusion(nn.Module):
    """A: inject full-resolution shallow RGB detail into UPerNet logits."""
    def __init__(self):
        super().__init__()
        self.detail=nn.Sequential(nn.Conv2d(3,32,3,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU(inplace=True),nn.Conv2d(32,1,3,padding=1))
        nn.init.zeros_(self.detail[-1].weight);nn.init.zeros_(self.detail[-1].bias)
    def forward(self,x,logits):return logits+self.detail(x)

class AttentionGate(nn.Module):
    """B: gate shallowest backbone feature with semantic stage-2 context."""
    def __init__(self):
        super().__init__()
        self.low=nn.Conv2d(96,32,1,bias=False)
        self.context=nn.Conv2d(192,32,1,bias=False)
        self.gate=nn.Conv2d(32,1,1)
        nn.init.zeros_(self.gate.weight);nn.init.zeros_(self.gate.bias)
    def forward(self,f1,f2):
        ctx=F.interpolate(self.context(f2),size=f1.shape[-2:],mode='bilinear',align_corners=False)
        # gate starts at identity; learns to suppress/amplify features
        return f1*(2*torch.sigmoid(self.gate(F.relu(self.low(f1)+ctx))))

class MultiScaleDetail(nn.Module):
    """C: parallel dilation 1/2/3 shallow RGB detail branches; residual logit correction."""
    def __init__(self):
        super().__init__()
        self.branches=nn.ModuleList([nn.Sequential(nn.Conv2d(3,16,3,padding=d,dilation=d,bias=False),nn.BatchNorm2d(16),nn.ReLU(inplace=True)) for d in (1,2,3)])
        self.out=nn.Conv2d(48,1,1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,x,logits):return logits+self.out(torch.cat([b(x) for b in self.branches],dim=1))

class ConvNeXtTeam(nn.Module):
    def __init__(self,variant='vanilla'):
        super().__init__()
        if variant not in VARIANTS:raise ValueError(variant)
        self.variant=variant
        self.base=ConvNeXtUPerNet() # pretrained=True in original code
        if variant=='modified_a':self.adapter=HighResolutionFusion()
        elif variant=='modified_b':self.adapter=AttentionGate()
        elif variant=='modified_c':self.adapter=MultiScaleDetail()
    def forward(self,x):
        if self.variant=='modified_b':
            # Run original backbone once, modifying only f1 before the original decode head.
            f1,f2,f3,f4=self.base.encoder(x)
            f1=self.adapter(f1,f2)
            main=self.base.decode_head((f1,f2,f3,f4))
            main=F.interpolate(main,size=x.shape[-2:],mode='bilinear',align_corners=False)
            if self.training:
                aux=self.base.auxiliary_head(f3)
                aux=F.interpolate(aux,size=x.shape[-2:],mode='bilinear',align_corners=False)
                return main,aux
            return main
        output=self.base(x)
        if self.variant=='vanilla':return output
        if isinstance(output,tuple):return self.adapter(x,output[0]),output[1]
        return self.adapter(x,output)

def build_model(variant):return ConvNeXtTeam(variant)
