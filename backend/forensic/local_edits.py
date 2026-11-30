"""Spatial camera/compression inconsistencies and closed, hard-edged selections."""

from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).parent
VERSION = "local-edits-v1"


def _cells(a):
    h, w = a.shape[:2]
    return a.reshape(h//8, 8, w//8, 8)


def trace_features(rgb):
    """Compare local residual statistics with nearby blocks and image-wide peers."""
    h, w = rgb.shape[:2]
    # Pad partial boundary blocks so the lattice stays aligned to the encoded origin.
    image = cv2.copyMakeBorder(rgb, 0, (-h)%8, 0, (-w)%8, cv2.BORDER_REPLICATE)
    planes = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb).astype(np.float32))
    fields = []
    for i, plane in enumerate(planes):
        residual = np.abs(plane - cv2.GaussianBlur(plane, (3,3), .8))
        energy = _cells(residual).mean((1,3))
        fields.append(np.log1p(energy))
        dx = np.abs(np.diff(plane, axis=1, prepend=plane[:, :1]))
        dy = np.abs(np.diff(plane, axis=0, prepend=plane[:1]))
        for diff, axis in ((dx, 3), (dy, 1)):
            profile = _cells(np.minimum(diff,32)).mean(1 if axis==3 else 3)
            if axis==1:
                profile = profile.transpose(0,2,1)
            normal = 1 + profile.mean(2)
            fields.append((profile[:,:,0]-profile[:,:,1:].mean(2))/normal)
            fields.append((profile[:,:,::2].mean(2)-profile[:,:,1::2].mean(2))/normal)
        if i == 0:
            fields.append(np.log1p(_cells(plane).std((1,3))))
            y_energy = energy
        else:
            fields.append(np.log((.6+energy)/(.6+y_energy)))
    # Local conformity to potential prior JPEG quantization steps. JPEG re-encoding
    # may preserve the primary lattice in the host but break it in a pasted region.
    from scipy.fft import dctn
    block = _cells(planes[0]-128).transpose(0,2,1,3)
    dct = dctn(block,axes=(2,3),norm="ortho")
    ac = np.stack([dct[:,:,v,u] for v,u in ((0,1),(1,0),(1,1),(0,2),(2,0),(1,2),(2,1))],axis=-1)
    qbase = np.array([11,12,12,10,14,14,13],np.float32)
    for scale in (.2,.32,.5,.65,.8,1.,1.3):
        step = np.maximum(2,np.rint(qbase*scale))
        coef = ac/step
        valid = np.abs(coef) >= .6
        err = np.minimum(np.abs(coef-np.rint(coef)),.4)
        fields.append((err*valid).sum(2)/np.maximum(1,valid.sum(2)))
    descriptors = []
    for field in fields:
        local = cv2.blur(field.astype(np.float32),(3,3))
        wider = cv2.blur(local,(9,9))
        center = np.median(local)
        spread = max(.04, float(np.median(np.abs(local-center))))
        descriptors.extend(((local-center)/spread, (wider-center)/spread, (local-wider)/spread))
    return np.clip(np.stack(descriptors,axis=-1),-16,16).astype(np.float32)


def _seams(image):
    """Extract persistent vertical luminance steps; transpose to find horizontal ones."""
    f = image.astype(np.float32)
    jump = np.diff(f, axis=1, prepend=f[:,:1])
    mag = np.abs(jump)
    near = (cv2.blur(mag, (7,1))*7-mag)/6
    sharp = np.clip((mag-1.3*near-3)/10,0,1)
    density = cv2.blur(sharp,(1,19))
    # A locally brightened selection adds a consistent signed step even where
    # underlying texture makes individual edge pixels weak or reverses their sign.
    clipped = np.clip(jump,-64,64)
    signed = cv2.blur(clipped,(1,25))
    baseline = (cv2.blur(signed,(7,1))*7-signed)/6
    exposure = np.abs(signed-baseline)/(6+cv2.blur(near,(1,25))*.55)
    density = np.maximum(density, np.minimum(.98,exposure*.51))
    strong = (density>.48) & (density >= cv2.dilate(density,np.ones((1,5),np.uint8))-.025)
    lines = []
    for x in np.flatnonzero(strong.sum(0)>=14):
        col = strong[:,x]
        bounds = np.flatnonzero(np.diff(np.r_[False,col,False]))
        for a,b in bounds.reshape(-1,2):
            if b-a>=14:
                lines.append((int(x),int(a),int(b),float(density[a:b,x].sum())))
    return sorted(lines,key=lambda l:-l[3])[:100], jump, near


def rectangle_candidates(rgb):
    h,w = rgb.shape[:2]
    scale = min(1., 768/max(h,w))
    if scale<1:
        rgb = cv2.resize(rgb,(max(1,round(w*scale)), max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    if min(gray.shape)<32:
        return [], []
    vertical,vjump,vnear = _seams(gray)
    horizontal,hjump,hnear = _seams(gray.T)
    def pairs(lines):
        for i,(x,a,b,_) in enumerate(lines):
            for y,c,d,_ in lines[i+1:]:
                if abs(x-y)<14 or min(b,d)-max(a,c)<14:
                    continue
                tolerance = max(8,.22*max(b-a,d-c))
                if abs(a-c)>tolerance or abs(b-d)>tolerance:
                    continue
                yield min(x,y),max(x,y),min(a,c),max(b,d)
    def snap(lines,guess,lo,hi):
        eligible = [(abs(pos-guess),pos) for pos,a,b,_ in lines
                    if abs(pos-guess)<=10 and min(hi,b)-max(lo,a)>.45*(hi-lo)]
        return min(eligible)[1] if eligible else guess
    boxes = set()
    for transpose,lines,cross in ((False,vertical,horizontal),(True,horizontal,vertical)):
        for x,y,a,b in pairs(lines):
            a = snap(cross,a,x,y)
            b = snap(cross,b,x,y)
            box = (a,x,b,y) if transpose else (x,a,y,b)
            l,t,r,bt = box
            if l>=3 and t>=3 and r<gray.shape[1]-3 and bt<gray.shape[0]-3 and (r-l)*(bt-t)<.7*gray.size:
                boxes.add(box)
    features, output = [], []
    for l,t,r,b in sorted(boxes):
        sides = []
        for jump,near,pos,lo,hi,sign in ((vjump,vnear,l,t,b,1),(vjump,vnear,r,t,b,-1),
                                         (hjump,hnear,t,l,r,1),(hjump,hnear,b,l,r,-1)):
            d = sign*jump[lo+2:hi-2,pos]
            if d.size<6:
                break
            n = near[lo+2:hi-2,pos]
            med = np.median(d)
            sides.append([np.mean(np.abs(d)>1.5*n+5),np.median(np.abs(d)/(n+2)),
                          med,np.median(np.abs(d-med))/(abs(med)+3),np.mean(np.abs(d)>8)])
        if len(sides)!=4:
            continue
        side = np.array(sides)
        if side[:,0].min()<.17:
            continue
        med = np.median(side[:,2])
        features.append([*np.sort(side[:,0]), *np.sort(side[:,1]), *np.sort(side[:,3]),
                         *np.sort(side[:,4]), abs(med), np.max(np.abs(side[:,2]-med))/(abs(med)+3)])
        output.append((round(l*w/gray.shape[1]),round(t*h/gray.shape[0]),
                       round(r*w/gray.shape[1]),round(b*h/gray.shape[0])))
    return output, features


@lru_cache(maxsize=1)
def models():
    bundle = ROOT/"models"/VERSION
    config = json.loads((bundle/"local-edits.json").read_text())
    if config["version"]!=VERSION:
        raise ValueError("Incompatible local edit model.")
    return (cv2.ml.RTrees_load(str(bundle/"trace-forest.xml.gz")),
            cv2.ml.RTrees_load(str(bundle/"seam-forest.xml.gz")), config)


def votes(model, rows):
    votes_ = model.getVotes(np.ascontiguousarray(rows,np.float32),0)
    return votes_[1:,1].astype(np.float32)/votes_[1:].sum(axis=1)


def signals(rgb, trace_model, seam_model):
    grid = trace_features(rgb)
    scores = votes(trace_model,grid.reshape(-1,grid.shape[-1])).reshape(grid.shape[:2])
    scores = cv2.blur(scores.astype(np.float32),(3,3))
    boxes, descriptors = rectangle_candidates(rgb)
    ranks = votes(seam_model, descriptors) if boxes else []
    return scores, list(zip(boxes,ranks))


def paint(shape, signals_, trace_cut, seam_cut, trace_fraction=.0008):
    scores, candidates = signals_
    _, labels, stats, _ = cv2.connectedComponentsWithStats((scores>=trace_cut).astype(np.uint8))
    keep = stats[:,cv2.CC_STAT_AREA] >= max(6, round(scores.size*trace_fraction))
    keep[0] = False
    patch = np.where(keep[labels], np.rint(128+127*scores),0).astype(np.uint8)
    result = patch.repeat(8,axis=0).repeat(8,axis=1)[:shape[0],:shape[1]].copy()
    for (l,t,r,b),score in candidates:
        if score>=seam_cut:
            np.maximum(result[t:b,l:r],round(128+127*score),out=result[t:b,l:r])
    return result
