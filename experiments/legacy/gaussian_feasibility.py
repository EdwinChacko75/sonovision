"""Synthetic scalar-field feasibility test. NOT UltraGauss, ultrasound simulation, or clinical validation."""
import json, time, platform
from pathlib import Path
import numpy as np
import torch
out=Path('/results'); out.mkdir(exist_ok=True)
torch.set_num_threads(4)
device='cuda'
def target(p):
    x,y,z=p.unbind(-1)
    body=torch.sigmoid(22*(1-(x/.72)**2-(y/.55)**2-(z/.78)**2))
    cavity=torch.sigmoid(30*(1-((x-.22)/.22)**2-((y+.05)/.22)**2-((z-.1)/.45)**2))
    return (body*(.65+.15*z)-.40*cavity).clamp(0,1)
def coords(z):
    a=torch.linspace(-1,1,40,device=device)
    zz,yy,xx=torch.meshgrid(z,a,a,indexing='ij')
    return torch.stack([xx,yy,zz],-1).reshape(-1,3)
class Field(torch.nn.Module):
    def __init__(self):
        super().__init__()
        a=torch.linspace(-.8,.8,4,device=device)
        c=torch.stack(torch.meshgrid(a,a,a,indexing='ij'),-1).reshape(-1,3)
        self.c=torch.nn.Parameter(c+.02*torch.randn_like(c))
        self.l=torch.nn.Parameter(torch.full_like(c,-1.7))
        self.w=torch.nn.Parameter(torch.zeros(64,device=device))
    def forward(self,p):
        d=(p[:,None,:]-self.c[None,:,:])/self.l.exp().clamp(.04,1)[None,:,:]
        return (torch.exp(-.5*(d*d).sum(-1))*self.w[None,:]).sum(-1)
ztest=(torch.arange(12,device=device)+.5)/12*1.6-.8
pt=coords(ztest); truth=target(pt)
results=[]; examples={}
for n in [4,8,16]:
    z=torch.linspace(-.9,.9,n,device=device); p=coords(z); y=target(p)
    # Piecewise linear interpolation between the same observed planes.
    idx=torch.searchsorted(z,ztest).clamp(1,n-1)
    alpha=((ztest-z[idx-1])/(z[idx]-z[idx-1]))[:,None,None]
    slices=y.reshape(n,40,40)
    base=((1-alpha)*slices[idx-1]+alpha*slices[idx]).reshape(-1)
    for seed in [0,1,2]:
        torch.manual_seed(seed); model=Field(); opt=torch.optim.Adam(model.parameters(),lr=.025)
        torch.cuda.synchronize(); start=time.perf_counter()
        for step in range(600):
            ix=torch.randint(len(p),(2048,),device=device)
            loss=((model(p[ix])-y[ix])**2).mean()
            opt.zero_grad();loss.backward();opt.step()
        torch.cuda.synchronize(); elapsed=time.perf_counter()-start
        with torch.no_grad():
            pred=model(pt).clamp(0,1)
            mse=((pred-truth)**2).mean().item(); bmse=((base-truth)**2).mean().item()
            trainmse=((model(p)-y)**2).mean().item()
        r=dict(input_planes=n,seed=seed,heldout_mse=mse,heldout_psnr_db=-10*np.log10(mse),baseline_mse=bmse,baseline_psnr_db=-10*np.log10(bmse),fit_seconds=elapsed,train_mse=trainmse)
        results.append(r);print(json.dumps(r),flush=True)
        if seed==0:
            examples[f'prediction_{n}']=pred.cpu().numpy().reshape(12,40,40)
            examples[f'baseline_{n}']=base.cpu().numpy().reshape(12,40,40)
examples['truth']=truth.cpu().numpy().reshape(12,40,40)
examples['ztest']=ztest.cpu().numpy()
np.savez(out/'examples.npz',**examples)
metadata=dict(description=__doc__,gpu=torch.cuda.get_device_name(0),torch_version=torch.__version__,architecture=platform.machine(),gaussians=64,resolution=40,iterations=600,batch_size=2048,seeds=[0,1,2],test_planes=12,psnr_data_range=1.0,results=results)
(out/'results.json').write_text(json.dumps(metadata,indent=2))
