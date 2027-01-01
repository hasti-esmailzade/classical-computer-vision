"""Recovered robust fitting and segmentation methods from coursework."""

import numpy as np

import heapq

def fit_line_ols(points):
    x=points[:,0]
    y=points[:,1]
    A=np.column_stack((x,np.ones_like(x)))
    m,c=np.linalg.lstsq(A,y,rcond=None)[0]
    return m,c

def fit_line_tls(points):
    centroid=np.mean(points,axis=0)
    centered=points-centroid
    _,_,Vt=np.linalg.svd(centered)
    direction=Vt[0]
    direction=direction/np.linalg.norm(direction)
    return direction[0],direction[1],centroid[0],centroid[1]

def iterative_ransac_lines(points,num_lines,threshold,max_iters):
    models=[]; inliers_list=[]; remaining_points=points.copy()
    for _ in range(num_lines):
        if len(remaining_points)<2: break
        best=None; best_mask=None; best_count=0
        for _ in range(max_iters):
            idx=np.random.choice(len(remaining_points),2,replace=False)
            sample=remaining_points[idx]
            vx,vy,x0,y0=fit_line_tls(sample)
            n=np.array([-vy,vx])
            d=np.abs((remaining_points-[x0,y0])@n)
            mask=d<threshold
            c=mask.sum()
            if c>best_count:
                best_count=c; best_mask=mask
        if best_mask is None: break
        model=fit_line_tls(remaining_points[best_mask])
        models.append(model)
        inliers_list.append(remaining_points[best_mask])
        remaining_points=remaining_points[~best_mask]
    return models,inliers_list

def gradient_hough_transform(edge_image,gradient_angles,rho_res,theta_res,angle_tolerance):
    H,W=edge_image.shape
    D=np.ceil(np.sqrt(H*H+W*W))
    rho_values=np.arange(-D,D+rho_res,rho_res)
    theta_values=np.arange(0,np.pi,theta_res)
    acc=np.zeros((len(rho_values),len(theta_values)),dtype=int)
    ys,xs=np.where(edge_image>0)
    for y,x in zip(ys,xs):
        phi=gradient_angles[y,x]%np.pi
        diff=np.abs((theta_values-phi+np.pi/2)%np.pi-np.pi/2)
        valid=diff<=angle_tolerance
        th=theta_values[valid]
        rho=x*np.cos(th)+y*np.sin(th)
        ridx=np.round((rho-rho_values[0])/rho_res).astype(int)
        tidx=np.where(valid)[0]
        np.add.at(acc,(ridx,tidx),1)
    return acc,rho_values,theta_values

def extract_peaks_nms(accumulator,num_peaks,neighborhood_size):
    acc=accumulator.copy()
    peaks=[]
    for _ in range(num_peaks):
        idx=np.unravel_index(np.argmax(acc),acc.shape)
        if acc[idx]==0: break
        peaks.append(idx)
        r,c=idx
        r1=max(0,r-neighborhood_size);r2=min(acc.shape[0],r+neighborhood_size+1)
        c1=max(0,c-neighborhood_size);c2=min(acc.shape[1],c+neighborhood_size+1)
        acc[r1:r2,c1:c2]=0
    return peaks

def multi_otsu_threshold(image):
    hist=np.bincount(image.ravel(),minlength=256).astype(float)
    p=hist/hist.sum()
    levels=np.arange(256)
    omega=np.cumsum(p)
    m=np.cumsum(levels*p)
    mu_t=m[-1]
    best=-1;k1b=0;k2b=0
    for k1 in range(1,255):
        for k2 in range(k1+1,255):
            w0=omega[k1]
            w1=omega[k2]-omega[k1]
            w2=1-omega[k2]
            if min(w0,w1,w2)<=1e-10: continue
            mu0=m[k1]/w0
            mu1=(m[k2]-m[k1])/w1
            mu2=(m[-1]-m[k2])/w2
            sb=w0*(mu0-mu_t)**2+w1*(mu1-mu_t)**2+w2*(mu2-mu_t)**2
            if sb>best:
                best=sb;k1b=k1;k2b=k2
    return k1b,k2b

def mean_shift_segmentation(image,spatial_bandwidth,color_bandwidth,num_seeds,max_iters,tol=1e-3):
    from scipy.spatial import cKDTree
    from skimage.color import rgb2lab, lab2rgb
    lab=rgb2lab(image)
    H,W,_=lab.shape
    y,x=np.mgrid[0:H,0:W]
    F=np.column_stack([lab.reshape(-1,3),x.ravel(),y.ravel()])
    Fn=F/np.array([color_bandwidth]*3+[spatial_bandwidth]*2)
    tree=cKDTree(Fn)
    seeds=Fn[np.random.choice(len(Fn),min(num_seeds,len(Fn)),replace=False)]
    modes=[]
    for seed in seeds:
        s=seed.copy()
        for _ in range(max_iters):
            idx=tree.query_ball_point(s,1.0)
            new=np.mean(Fn[idx],axis=0)
            if np.linalg.norm(new-s)<tol:
                s=new
                break
            s=new
        modes.append(s)
    modes=np.array(modes)
    keep=[]
    for m in modes:
        if len(keep)==0 or np.min(np.linalg.norm(np.array(keep)-m,axis=1))>1:
            keep.append(m)
    keep=np.array(keep)
    _,idx=cKDTree(keep).query(Fn)
    out=np.zeros((len(Fn),3))
    for i,m in enumerate(keep):
        out[idx==i]=m[:3]*color_bandwidth
    rgb=lab2rgb(out.reshape(H,W,3))
    return (np.clip(rgb,0,1)*255).astype(np.uint8)

def marker_watershed(gradient_image,markers):
    WSHED=-1; INQUEUE=-2
    labels=markers.copy()
    H,W=labels.shape
    pq=[]
    dirs=[(-1,0),(1,0),(0,-1),(0,1)]
    for r in range(H):
        for c in range(W):
            if labels[r,c]>0:
                for dr,dc in dirs:
                    nr,nc=r+dr,c+dc
                    if 0<=nr<H and 0<=nc<W and labels[nr,nc]==0:
                        heapq.heappush(pq,(gradient_image[nr,nc],nr,nc))
                        labels[nr,nc]=INQUEUE
    while pq:
        _,r,c=heapq.heappop(pq)
        neigh=set()
        for dr,dc in dirs:
            nr,nc=r+dr,c+dc
            if 0<=nr<H and 0<=nc<W and labels[nr,nc]>0:
                neigh.add(labels[nr,nc])
        labels[r,c]=neigh.pop() if len(neigh)==1 else (WSHED if len(neigh)>1 else labels[r,c])
        for dr,dc in dirs:
            nr,nc=r+dr,c+dc
            if 0<=nr<H and 0<=nc<W and labels[nr,nc]==0:
                heapq.heappush(pq,(gradient_image[nr,nc],nr,nc))
                labels[nr,nc]=INQUEUE
    return labels
