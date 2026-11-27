"""Gaussian scalar-field comparison on bundled simulated ultrasound. 2048 diagonal Gaussians, 10000 updates, seed 0/1/2. NOT UltraGauss or acoustic splatting."""
import hashlib,json,time,subprocess
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import uniform_filter
import torch
from torch import nn
import torch.nn.functional as F
root=Path('/results'); data=root/'UltraNeRF-Studio/data/synthetic_testing/l2'; out=root/'gaussian_ultrasound_study';out.mkdir(exist_ok=True)
torch.set_num_threads(4)
raw=np.load(data/'images.npy');poses=np.load(data/'poses.npy')
# Area average 4x4 blocks to limit cost, retaining the same field of view.
y=raw.astype(np.float32).reshape(200,128,4,64,4).mean((2,4))/255.
# Pixel centers of original renderer bins: lateral arange(-W/2,W/2)*80/W,
# depth linspace(0,139,H). Average original coordinates over each 4-pixel block.
x=(np.arange(256)-128)*80/256; depth=np.linspace(0,139,512)
x=x.reshape(64,4).mean(1);depth=depth.reshape(128,4).mean(1)
dd,xx=np.meshgrid(depth,x,indexing='ij'); local=np.stack([xx,dd,np.zeros_like(xx)],-1)
p=np.einsum('nij,hwj->nhwi',poses[:,:3,:3],local)+poses[:,None,None,:3,3]
def ssim(a,b):
    ua=uniform_filter(a,7);ub=uniform_filter(b,7)
    va=(uniform_filter(a*a,7)-ua*ua)*49/48
    vb=(uniform_filter(b*b,7)-ub*ub)*49/48
    cov=(uniform_filter(a*b,7)-ua*ub)*49/48
    s=((2*ua*ub+.01**2)*(2*cov+.03**2))/((ua*ua+ub*ub+.01**2)*(va+vb+.03**2))
    return float(s[3:-3,3:-3].mean())
def metrics(pred,truth):
    mse=((pred-truth)**2).mean((1,2)); psnr=-10*np.log10(mse)
    ss=np.array([ssim(a,b) for a,b in zip(pred,truth)])
    return dict(mean_psnr_db=float(psnr.mean()),std_psnr_db=float(psnr.std()),mean_ssim=float(ss.mean()),per_frame_psnr_db=psnr.tolist(),per_frame_ssim=ss.tolist())
class INR(nn.Module):
    # Direct Gaussian scalar intensity field; no ultrasound acoustic renderer.
    def __init__(self):
        super().__init__()
        ids=torch.randperm(len(X),device='cuda')[:2048]
        self.centers=nn.Parameter(X[ids].clone())
        self.log_scales=nn.Parameter(torch.full((2048,3),-3.2,device='cuda'))
        self.weights=nn.Parameter(torch.full((2048,),.02,device='cuda'))
        self.bias=nn.Parameter(torch.tensor(0.,device='cuda'))
    def forward(self,x):
        # Pairwise anisotropic Mahalanobis distance without N x K x 3 expansion.
        inv=self.log_scales.clamp(-5.,0.).exp().square().reciprocal()
        d=x.square()@inv.T-2*x@(self.centers*inv).T+(self.centers.square()*inv).sum(-1)
        return (torch.exp(-.5*d.clamp_min(0))*self.weights).sum(-1)+self.bias

report=dict(description=__doc__,repository='https://github.com/mfazampour/UltraNeRF-Studio',commit=subprocess.check_output(['git','-C',str(root/'UltraNeRF-Studio'),'rev-parse','HEAD'],text=True).strip(),dataset='data/synthetic_testing/l2',original_shape=list(raw.shape),working_shape=list(y.shape),poses_shape=list(poses.shape),labels_available=(data/'labels.npy').exists(),hashes={f:hashlib.sha256((data/f).read_bytes()).hexdigest() for f in ['images.npy','poses.npy']},geometry='80 mm width,139 mm depth from config_base_nerf.txt; probe-to-world convention from get_rays_us_linear; original pixel coordinates averaged over 4x4 blocks',gpu=torch.cuda.get_device_name(0),torch_version=torch.__version__,seeds=[0,1,2],training_frames=120,fixed_test_frames=list(range(90,110)),exclusion_buffers=[0,10,30],iterations=10000,psnr_data_range=1.0,ssim='7x7 uniform window, sample covariance, K1=.01,K2=.03, data_range=1; mean over valid interior',results={})
R=poses[:,:3,:3];report['pose_audit']=dict(finite=bool(np.isfinite(poses).all()),max_orthogonality_error=float(np.abs(R.transpose(0,2,1)@R-np.eye(3)).max()),determinant_range=[float(np.linalg.det(R).min()),float(np.linalg.det(R).max())],translation_min_mm=poses[:,:3,3].min(0).tolist(),translation_max_mm=poses[:,:3,3].max(0).tolist())
for buffer in [0,10,30]:
  for seed in [0,1,2]:
    name=f'buffer_{buffer}_seed_{seed}';test=np.arange(90,110)
    eligible=np.setdiff1d(np.arange(200),np.arange(90-buffer,110+buffer))
    train=eligible[np.round(np.linspace(0,len(eligible)-1,120)).astype(int)]; pt=p[train].reshape(-1,3); yt=y[train].ravel(); pq=p[test].reshape(-1,3)
    start=time.perf_counter(); tree=cKDTree(pt); d,ix=tree.query(pq,k=4,workers=4);w=1/np.maximum(d,1e-6)**2;pred=((yt[ix]*w).sum(1)/w.sum(1)).reshape(20,128,64)
    spatial=metrics(pred,y[test]);spatial['build_and_query_seconds']=time.perf_counter()-start
    torch.manual_seed(seed); center=pt.mean(0);scale=np.max(np.ptp(pt,axis=0))/2
    X=torch.tensor((pt-center)/scale,dtype=torch.float32,device='cuda');Y=torch.tensor(yt,device='cuda');Q=torch.tensor((pq-center)/scale,dtype=torch.float32,device='cuda')
    model=INR().cuda();opt=torch.optim.Adam(model.parameters(),lr=.0005)
    torch.cuda.synchronize();start=time.perf_counter();losses=[]
    for step in range(10000):
        inds=torch.randint(len(X),(2048,),device='cuda');loss=F.mse_loss(model(X[inds]),Y[inds]);opt.zero_grad();loss.backward();opt.step()
        if step%250==0:losses.append([step,float(loss.detach())]);print(name,step,float(loss.detach()),flush=True)
    torch.cuda.synchronize();fit=time.perf_counter()-start
    with torch.no_grad(): neural=torch.cat([model(c) for c in Q.split(2048)]).cpu().numpy().reshape(20,128,64)
    inr=metrics(neural,y[test]);inr['fit_seconds']=fit;inr['loss_history']=losses
    report['results'][name]=dict(train_indices=train.tolist(),test_indices=test.tolist(),spatial_idw=spatial,gaussian_field=inr,nearest_training_point_distance_mm=dict(mean=float(d[:,0].mean()),p95=float(np.quantile(d[:,0],.95))))
    np.savez(out/f'{name}_predictions.npz',truth=y[test],spatial=pred,neural=neural,test_indices=test)
    torch.save(model.state_dict(),out/f'{name}_gaussian_field.pt')
    print(name,json.dumps({k: {kk:vv for kk,vv in v.items() if kk.startswith('mean') or kk.endswith('seconds')} for k,v in [('spatial',spatial),('inr',inr)]}),flush=True)
    (out/'results.json').write_text(json.dumps(report,indent=2))
np.savez(out/'data_preview.npz',images=y[[0,40,80,120,160,199]],frame_indices=[0,40,80,120,160,199],translations=poses[:,:3,3],poses=poses)
