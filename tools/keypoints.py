"""Known-homography local feature test, not semantic landmark/pose evaluation.

Enhance each view independently: E(I) vs E(warp(I)), never just warp E(I).
This is a synthetic diagnostic; it does not establish real 3D-view invariance.
"""
from __future__ import annotations
import argparse,csv,hashlib
from pathlib import Path
import cv2
import numpy as np
import torch
from ohr.data import read_manifest,read_rgb,to_tensor
from ohr.runtime import load_checkpoint,select_device,write_json
from PIL import Image


def project(points,H):
    return cv2.perspectiveTransform(np.asarray(points,dtype=np.float32).reshape(-1,1,2),H).reshape(-1,2)


def feature_metrics(a,b,H,valid,detector_name='orb',nfeatures=1500,threshold=3.):
    detector=cv2.ORB_create(nfeatures=nfeatures) if detector_name=='orb' else cv2.SIFT_create(nfeatures=nfeatures)
    border=np.ones(a.shape[:2],np.uint8)*255;border[:16]=0;border[-16:]=0;border[:,:16]=0;border[:,-16:]=0
    mask=(border.astype(bool)&(valid>0)).astype(np.uint8)*255
    ka,da=detector.detectAndCompute(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),border)
    kb,db=detector.detectAndCompute(cv2.cvtColor(b,cv2.COLOR_RGB2GRAY),mask)
    result={'keypoints_a':len(ka),'keypoints_b':len(kb),'repeatability':0.,'ratio_matches':0,
            'correct_matches':0,'match_precision':0.,'ransac_inliers':0,'homography_corner_error_px':None}
    if not ka or not kb:return result
    pa=np.array([k.pt for k in ka]);pb=np.array([k.pt for k in kb]);pred=project(pa,H)
    h,w=a.shape[:2]
    inside=(pred[:,0]>=16)&(pred[:,0]<w-16)&(pred[:,1]>=16)&(pred[:,1]<h-16)
    back=project(pb,np.linalg.inv(H));inside_b=(back[:,0]>=16)&(back[:,0]<w-16)&(back[:,1]>=16)&(back[:,1]<h-16)
    p1,p2=pred[inside],pb[inside_b]
    if len(p1) and len(p2):
        # Greedy one-to-one spatial matches within the known-homography threshold.
        dist=np.linalg.norm(p1[:,None]-p2[None],axis=2);i,j=np.where(dist<=threshold)
        order=np.argsort(dist[i,j]);used_i=set();used_j=set()
        for q in order:
            ii,jj=int(i[q]),int(j[q])
            if ii not in used_i and jj not in used_j:used_i.add(ii);used_j.add(jj)
        result['repeatability']=len(used_i)/min(len(p1),len(p2))
    if da is None or db is None or len(db)<2:return result
    norm=cv2.NORM_HAMMING if detector_name=='orb' else cv2.NORM_L2
    matcher=cv2.BFMatcher(norm);matches=[]
    for pair in matcher.knnMatch(da,db,k=2):
        if len(pair)==2 and pair[0].distance<.75*pair[1].distance:
            m=pair[0]
            if inside[m.queryIdx] and inside_b[m.trainIdx]:matches.append(m)
    # One-to-one descriptors as well: keep the best source for each destination.
    unique={}
    for m in sorted(matches,key=lambda x:x.distance):unique.setdefault(m.trainIdx,m)
    matches=list(unique.values());result['ratio_matches']=len(matches)
    if not matches:return result
    src=np.array([pa[m.queryIdx] for m in matches],np.float32)
    dst=np.array([pb[m.trainIdx] for m in matches],np.float32)
    errors=np.linalg.norm(project(src,H)-dst,axis=1)
    result['correct_matches']=int((errors<=threshold).sum());result['match_precision']=float((errors<=threshold).mean())
    if len(matches)>=4:
        estimated,inliers=cv2.findHomography(src,dst,cv2.RANSAC,threshold)
        if estimated is not None and np.isfinite(estimated).all():
            corners=np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],np.float32)
            error=float(np.linalg.norm(project(corners,estimated)-project(corners,H),axis=1).mean())
            if np.isfinite(error):result['homography_corner_error_px']=error
            result['ransac_inliers']=int(inliers.sum())
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--checkpoint')
    p.add_argument('--output',required=True);p.add_argument('--device',default='auto')
    p.add_argument('--detector',choices=['orb','sift'],default='orb');p.add_argument('--max-side',type=int,default=640)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--trials',type=int,default=3)
    a=p.parse_args()
    if a.max_side<64 or a.trials<1:raise ValueError('Require max-side>=64 and trials>=1.')
    device=select_device(a.device);torch.set_num_threads(2);cv2.setRNGSeed(a.seed)
    model=None
    if a.checkpoint:model,_=load_checkpoint(a.checkpoint,device)
    rows=read_manifest(a.manifest,False);results=[]
    def enhanced(arr):
        if model is None:return arr
        with torch.inference_mode():
            y=model(torch.from_numpy(arr.astype(np.float32)/255).permute(2,0,1)[None].to(device))
        return np.rint(y[0].clamp(0,1).permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
    for row in rows:
        image=read_rgb(row['input']);scale=min(1.,a.max_side/max(image.size))
        if scale<1:image=image.resize((round(image.width*scale),round(image.height*scale)),Image.Resampling.BILINEAR)
        raw=np.array(image);h,w=raw.shape[:2]
        if min(h,w)<64:raise ValueError('Keypoint evaluation needs images >=64x64.')
        ident=int(hashlib.sha256(row['id'].encode()).hexdigest()[:8],16)
        for trial in range(a.trials):
            rng=np.random.default_rng(a.seed+ident+trial)
            A=cv2.getRotationMatrix2D((w/2,h/2),float(rng.uniform(-12,12)),float(rng.uniform(.9,1.1)))
            H=np.eye(3);H[:2]=A;H[0,2]+=rng.uniform(-.04,.04)*w;H[1,2]+=rng.uniform(-.04,.04)*h
            H[2,0]=rng.uniform(-.0001,.0001);H[2,1]=rng.uniform(-.0001,.0001)
            warped=cv2.warpPerspective(raw,H,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            valid=cv2.warpPerspective(np.ones((h,w),np.uint8)*255,H,(w,h),flags=cv2.INTER_NEAREST)
            # Erosion excludes warp interpolation/border artifacts from keypoint support.
            valid=cv2.erode(valid,np.ones((17,17),np.uint8))
            modes=[('raw',raw,warped)]
            if model is not None:modes.append(('enhanced',enhanced(raw),enhanced(warped)))
            for name,im1,im2 in modes:
                result=feature_metrics(im1,im2,H,valid,a.detector)
                results.append({'id':row['id'],'trial':trial,'method':name,**result})
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    with (out/'keypoints.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    write_json(out/'protocol.json',{'arguments':vars(a),'opencv':cv2.__version__,
          'note':'Synthetic known homographies, threshold=3 px, ratio=0.75; not real-view matching or semantic keypoints.'})
    print(f'{len(results)} rows saved to {out}')


if __name__=='__main__':main()

