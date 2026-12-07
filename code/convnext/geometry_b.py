"""Geometry-aware extension of the original Modified B (ConvNeXt-T + UPerNet).
Preserves encoder, decoder, auxiliary head, and 2*sigmoid attention behavior.
"""
import torch
from torch import nn
import torch.nn.functional as F
from .models import ConvNeXtTeam

class StructureTensor(nn.Module):
    def __init__(self, eps=1e-6, window=5):
        super().__init__()
        self.eps=eps
        if window % 2 != 1: raise ValueError('window must be odd')
        self.window=window
        sx=torch.tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]])/8.
        self.register_buffer('sx',sx[None,None])
        self.register_buffer('sy',sx.T.contiguous()[None,None])
        self.register_buffer('rgb',torch.tensor([.2989,.5870,.1140])[None,:,None,None])
    def forward(self,image,size):
        # Original BCL dataset passes images in [0,1], not ImageNet normalized.
        with torch.no_grad():
            gray=(image.float()*self.rgb).sum(dim=1,keepdim=True)
            gx=F.conv2d(F.pad(gray,(1,1,1,1),mode='replicate'),self.sx)
            gy=F.conv2d(F.pad(gray,(1,1,1,1),mode='replicate'),self.sy)
            p=self.window//2
            def avg(x):
                return F.avg_pool2d(F.pad(x,(p,p,p,p),mode='replicate'),self.window,stride=1)
            a=avg(gx*gx); b=avg(gx*gy); c=avg(gy*gy)
            delta=torch.sqrt((a-c).square()+4*b.square())
            tr=a+c
            coherence=delta/(tr+self.eps)
            # Orientation channels attenuated in low-energy flat areas.
            cos2=(a-c)/(delta+self.eps)
            sin2=(2*b)/(delta+self.eps)
            geom=torch.cat((coherence,cos2,sin2),dim=1)
            return F.interpolate(geom,size=size,mode='bilinear',align_corners=False)

class GeometryAttentionGate(nn.Module):
    def __init__(self, original_gate):
        super().__init__()
        # Keep the exact original names/weights so checkpoint transfer is exact.
        self.low=original_gate.low
        self.context=original_gate.context
        self.gate=original_gate.gate
        self.tensor=StructureTensor()
        self.geometry=nn.Conv2d(3,32,1,bias=False)
        nn.init.zeros_(self.geometry.weight)
    def forward(self,f1,f2,image):
        ctx=F.interpolate(self.context(f2),size=f1.shape[-2:],mode='bilinear',align_corners=False)
        geom=self.tensor(image,size=f1.shape[-2:]).to(dtype=f1.dtype)
        q=F.relu(self.low(f1)+ctx+self.geometry(geom))
        alpha=2*torch.sigmoid(self.gate(q))
        return f1*alpha

class GeometryModifiedB(ConvNeXtTeam):
    def __init__(self):
        super().__init__('modified_b')
        self.adapter=GeometryAttentionGate(self.adapter)
    def forward(self,x):
        f1,f2,f3,f4=self.base.encoder(x)
        f1=self.adapter(f1,f2,x)
        main=self.base.decode_head((f1,f2,f3,f4))
        main=F.interpolate(main,size=x.shape[-2:],mode='bilinear',align_corners=False)
        if self.training:
            aux=self.base.auxiliary_head(f3)
            aux=F.interpolate(aux,size=x.shape[-2:],mode='bilinear',align_corners=False)
            return main,aux
        return main

def load_modified_b_checkpoint(model,checkpoint_path):
    obj=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    state=obj.get('model_state_dict',obj) if isinstance(obj,dict) else obj
    # Old B adapter keys low/context/gate map directly to the new gate.
    result=model.load_state_dict(state,strict=False)
    expected={'adapter.geometry.weight'}
    missing=set(result.missing_keys)
    if missing != expected or result.unexpected_keys:
        raise RuntimeError(f'Checkpoint incompatible. Missing={missing}; unexpected={result.unexpected_keys}')
    print('Loaded Modified B weights; new geometry projection starts at zero.')
