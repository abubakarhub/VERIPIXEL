"""Fit region detectors and evaluate the deployed overlay on source-disjoint photos."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from itertools import chain
from functools import partial
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, JpegImagePlugin

from backend.forensic import local_edits as le
from backend.forensic.pipeline import run
from .train_highlights import counts, metrics, variants
from .simulator import encode


# Perceptual-hash distance <=10 and 32px luminance correlation >.90 against BSDS500.
# Exclude their full donor/host components before either corpus is measured.
SHARED_SOURCES = {"ani0016","ani0029","ani0054","ani0056","arc0098","art0009","sec0002"}


def casia(root):
    photos = sorted(root.glob("*/Au/Au/*.jpg"))
    edits = sorted(root.glob("*/Modified Tp/Tp/Sp/*.jpg"))
    masks = {p.stem[:-3].lower():p for p in root.glob("*/Sp/*_gt.png")}
    parents = {}
    def family(k):
        parents.setdefault(k,k)
        if parents[k]!=k:
            parents[k] = family(parents[k])
        return parents[k]
    def unite(a,b):
        a,b = sorted((family(a),family(b)))
        parents[b] = a
    by_digest, rows, excluded = {}, [], []
    for p in photos:
        k = p.stem.lower()[3:].replace("_","")
        digest = sha256(p.read_bytes()).hexdigest()
        unite(k,by_digest.setdefault(digest,k))
        rows.append((p,None,k))
    for p in edits:
        ids = re.findall(r"(?:_|^)([a-z]{3}\d{3,6})(?=[_.]|$)",p.stem.lower())
        mask = masks.get(p.stem.lower())
        if len(ids)!=2 or mask is None:
            excluded.append(p.name)
            continue
        with Image.open(p) as im, Image.open(mask) as ref:
            if im.size!=ref.size or ref.convert("L").getextrema()[1]<128:
                excluded.append(p.name)
                continue
        unite(*ids)
        rows.append((p,mask,ids[0]))
    groups = sorted({family(k) for _,_,k in rows})
    rng = np.random.default_rng(618)
    splits = {g: ("train" if i<len(groups)*.6 else "val" if i<len(groups)*.8 else "test")
              for i,g in enumerate(rng.permutation(groups))}
    shared = {family(k) for k in SHARED_SOURCES}
    excluded.extend(p.name for p,_,k in rows if family(k) in shared)
    return [(splits[family(k)],p,mask) for p,mask,k in rows if family(k) not in shared],excluded


def cases(args, split):
    ca, excluded = casia(args.casia)
    cases_ = [("casia",p,m) for s,p,m in ca if s==split]
    photos = sorted((args.bsds/split).glob("*.jpg"))
    if len(photos)!={"train":200,"val":100,"test":200}[split]:
        raise ValueError("Incomplete Berkeley split.")
    cases_ += [("bsds",p,d) for p,d in zip(photos,photos[1:]+photos[:1])]
    return cases_,excluded


def matched_export(rgb, exemplar):
    with Image.open(exemplar) as ref:
        tables, sampling = ref.quantization, JpegImagePlugin.get_sampling(ref)
    buf = BytesIO()
    Image.fromarray(rgb).save(buf,"JPEG",qtables=tables,subsampling=sampling)
    with Image.open(BytesIO(buf.getvalue())) as im:
        return np.array(im.convert("RGB"))


def images(case):
    dataset,p,ref = case
    if dataset=="bsds":
        yield from variants(p,ref)
    else:
        with Image.open(p) as im:
            rgb = np.array(im.convert("RGB"))
        if ref:
            with Image.open(ref) as im:
                yield "splice",rgb,"JPEG",np.array(im.convert("L"))
        else:
            yield "original",rgb,"JPEG",None
            # A second JPEG save alone is a clean control for local manipulation.
            buf = BytesIO()
            quality = (60,75,88,96)[int(sha256(p.name.encode()).hexdigest()[:4],16)%4]
            Image.fromarray(rgb).save(buf,"JPEG",quality=quality)
            with Image.open(BytesIO(buf.getvalue())) as im:
                yield "reexport",np.array(im.convert("RGB")),"JPEG",None


def training_rows(case):
    rng = np.random.default_rng(int(sha256(case[1].name.encode()).hexdigest()[:8],16))
    trace, seam = [], []
    for kind,rgb,fmt,mask in images(case):
        if "copy" in kind:
            continue
        grid = le.trace_features(rgb)
        target = np.zeros(grid.shape[:2],bool)
        if mask is not None:
            pad = np.pad(mask,((0,(-mask.shape[0])%8),(0,(-mask.shape[1])%8)))
            target = le._cells(pad).mean((1,3))>127
        for value, cap in ((True,90),(False,180)):
            indices = np.flatnonzero(target.ravel()==value)
            take = rng.choice(indices,min(len(indices),cap),replace=False)
            trace.append((grid.reshape(-1,grid.shape[-1])[take],np.full(len(take),int(value),np.int32)))
        boxes, desc = le.rectangle_candidates(rgb)
        if not boxes:
            continue
        pixels = mask>127 if mask is not None else np.zeros(rgb.shape[:2],bool)
        area = pixels.sum()
        for (l,t,r,b),v in zip(boxes,desc):
            hit = pixels[t:b,l:r].sum()
            iou = hit / max(1,(r-l)*(b-t)+area-hit)
            if iou>.65 or iou<.1:
                seam.append((v,int(iou>.65)))
    return trace,seam


def forest(x,y,path):
    cv2.setRNGSeed(42)
    m = cv2.ml.RTrees_create()
    m.setMaxDepth(13)
    m.setMinSampleCount(8)
    m.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER,48,0))
    if not m.train(np.ascontiguousarray(x,np.float32),cv2.ml.ROW_SAMPLE,np.asarray(y,np.int32)):
        raise ValueError("Could not train region forest")
    m.save(str(path))
    return m


def evaluate_case(case, exemplar):
    dataset,p,_ = case
    output = []
    variants_ = images(case)
    if dataset=="casia" and case[2] is None:
        with Image.open(p) as im:
            exported = matched_export(np.array(im.convert("RGB")),exemplar)
        variants_ = chain(variants_,[("matched_export",exported,"JPEG",None)])
    if dataset=="bsds":
        # Separate transfer check: a soft radial exposure selection, unseen during fitting.
        with Image.open(p) as im:
            base = np.array(im.convert("RGB"))
        rng = np.random.default_rng(int(p.stem)+1088)
        h,w = base.shape[:2]
        y,x = np.ogrid[:h,:w]
        dx = (x-rng.uniform(.3,.7)*w)/(.18*w)
        dy = (y-rng.uniform(.3,.7)*h)/(.22*h)
        alpha = np.clip((1.15-np.sqrt(dx*dx+dy*dy))/.35,0,1)
        shift = rng.choice([-32,32])*alpha[:,:,None]
        edited,_,fmt = encode(np.rint(base+shift).clip(0,255).astype(np.uint8),88)
        variants_ = chain(variants_,[("feathered_brightness",edited,fmt,(255*(alpha>=.5)).astype(np.uint8))])
    for kind,rgb,fmt,mask in variants_:
        _, maps = run(rgb,fmt)
        truth = None if mask is None else mask>127
        for key in ("feature_regions","fusion"):
            output.append((dataset,kind,key,counts(maps[key]>0,truth)))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("fit","test","controls"))
    parser.add_argument("--bsds",type=Path,default=Path("datasets/BSR/BSDS500/data/images"))
    parser.add_argument("--casia",type=Path,default=Path("datasets/casia1"))
    parser.add_argument("--out",type=Path,default=Path("results/local-edits"))
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    model_dir = args.out/"model"
    model_dir.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    with ThreadPoolExecutor(4) as pool:
        if args.action=="controls":
            calibrate_controls(args,pool)
            return
        if args.action=="test":
            items,excluded = cases(args,"test")
            exemplar = next(p for s,p,mask in casia(args.casia)[0] if s=="train" and mask is not None)
            result = defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
            for index,batch in enumerate(pool.map(partial(evaluate_case,exemplar=exemplar),items),1):
                for data,kind,key,c in batch:
                    result[data][key][kind].append(c)
                if index%50==0:
                    print(f"Evaluated {index}/{len(items)} source entries.",flush=True)
            obj = {d:{key:{k:metrics(rows) for k,rows in layers.items()} for key,layers in v.items()}
                   for d,v in result.items()}
            obj["excluded_casia_files_before_split"] = excluded
            (args.out/"photo-test.json").write_text(json.dumps(obj,indent=2))
            print({d:{k:(m["images"],m["any_highlight"],m["localized_iou_10"]) for k,m in v["fusion"].items()}
                   for d,v in obj.items() if isinstance(v,dict)})
            return
        items,_ = cases(args,"train")
        trace,seam = [],[]
        for a,b in pool.map(training_rows,items):
            trace.extend(a)
            seam.extend(b)
        x,y = map(np.concatenate,zip(*trace))
        trace_count = len(y)
        print(f"Fitting {len(y):,} trace samples and {len(seam):,} boundary candidates.",flush=True)
        trace_model = forest(x,y,model_dir/"trace-forest.xml.gz")
        sx,sy = zip(*seam)
        seam_model = forest(sx,sy,model_dir/"seam-forest.xml.gz")
        cuts = np.r_[np.arange(.1,1.001,.025),1.01]
        def validation(case):
            rows = []
            for kind,rgb,fmt,truth in images(case):
                if "copy" in kind:
                    continue
                sig = le.signals(rgb,trace_model,seam_model)
                for name in ("trace","seam"):
                    for j,c in enumerate(cuts):
                        marking = le.paint(rgb.shape[:2],sig,c if name=="trace" else 2,c if name=="seam" else 2)
                        marked,hit,total = counts(marking>0,truth)
                        rows.append((name,j,case[0],kind,marked,hit,total))
            return rows
        stats = defaultdict(lambda:[0,0,0,0,0])
        for batch in pool.map(validation,cases(args,"val")[0]):
            for name,j,data,kind,p,t,g in batch:
                s = stats[name,j,data,kind]
                s[0]+=1
                s[1]+=bool(p)
                s[2]+=bool(t and t>=.10*(p+g-t))
                s[3]+=p
                s[4]+=t
        settings = {"version":le.VERSION}
        for name in ("trace","seam"):
            choices = []
            for j,c in enumerate(cuts):
                caught = []
                false = 0
                for ds in ("casia","bsds"):
                    ctrls = [stats[name,j,ds,k] for k in ("original","reexport")]
                    flagged = sum(s[1] for s in ctrls)
                    if flagged > .01*sum(s[0] for s in ctrls):
                        break
                    false += flagged
                    for kind in (("splice",) if ds=="casia" else ("splice","brightness")):
                        n,_,localized,_,_ = stats[name,j,ds,kind]
                        caught.append(localized / n)
                else:
                    choices.append((sum(caught),-false,float(c)))
            settings[name] = max(choices)[2]
        print("Locked cutoffs",settings,flush=True)
        (model_dir/"local-edits.json").write_text(json.dumps(settings,indent=2))
        (args.out/"calibration.json").write_text(json.dumps({
            "settings":settings,"train_pixel_samples":trace_count,"train_seam_labels":dict(Counter(sy)),
            "validation_rows":[[name,float(cuts[j]),ds,k,*s] for (name,j,ds,k),s in stats.items()]},indent=2))


def calibrate_controls(args,pool):
    """Raise cutoffs if codec-matched re-exports or genuine repetitions trigger alarms."""
    import pyarrow.parquet as pq
    from backend.forensic.highlights import load_confirmation
    model_dir = args.out/"model"
    trace = cv2.ml.RTrees_load(str(model_dir/"trace-forest.xml.gz"))
    seam = cv2.ml.RTrees_load(str(model_dir/"seam-forest.xml.gz"))
    initial = json.loads((args.out/"calibration.json").read_text())["settings"]
    settings = dict(initial)
    rows,_ = casia(args.casia)
    exemplar = next(p for s,p,m in rows if s=="train" and m is not None)
    def codec_control(p):
        with Image.open(p) as im:
            rgb = matched_export(np.array(im.convert("RGB")),exemplar)
        return rgb.shape[:2],le.signals(rgb,trace,seam)
    controls = {"matched_jpeg":list(pool.map(codec_control,[p for s,p,m in rows if s=="val" and m is None])),
                "repetitions":[]}
    calibration_families = set(load_confirmation()["calibration_families"])
    def repeat_control(row):
        with Image.open(BytesIO(row["image"]["bytes"])) as im:
            rgb = np.array(im.convert("RGB"))
        return rgb.shape[:2],le.signals(rgb,trace,seam)
    for batch in pq.ParquetFile("datasets/coverage.parquet").iter_batches(batch_size=8):
        subset = [r for r in batch.to_pylist()
                  if not r["label"] and int(r["filename_source_id"]) in calibration_families]
        controls["repetitions"].extend(pool.map(repeat_control,subset))
    cuts = np.unique(np.r_[initial["seam"],np.arange(.025,1.001,.025),1.01])
    for c in cuts[cuts>=initial["seam"]]:
        if all(sum(le.paint(shape,sig,2,c).any() for shape,sig in group)<=int(len(group)*.01)
               for group in controls.values()):
            settings["seam"]=float(c)
            break
    # A low-scoring but extensive cluster can be stronger evidence than a tiny peak.
    # Quantify the actual native-resolution overlap of each component once per cutoff.
    def val_fields(case):
        found = []
        for k,rgb,fmt,mask in images(case):
            if "copy" in k:
                continue
            g = le.trace_features(rgb)
            score = le.votes(trace,g.reshape(-1,g.shape[-1])).reshape(g.shape[:2])
            score = cv2.blur(score.astype(np.float32),(3,3))
            found.append((case[0],k,rgb.shape[:2],score,mask))
        return found
    fields = [row for batch in pool.map(val_fields,cases(args,"val")[0]) for row in batch]
    fields.extend((ds,"original",shape,sig[0],None) for ds,rows_ in controls.items() for shape,sig in rows_)
    areas = (.0008,.003,.008,.015,.03)
    cuts = np.r_[np.arange(.075,.976,.025),1.01]
    totals = defaultdict(lambda:np.zeros((len(cuts),len(areas),5),np.int64))
    for ds,k,(h,w),scores,mask in fields:
        section = totals[ds,k]
        def per_block(x):
            return le._cells(np.pad(x,((0,(-h)%8),(0,(-w)%8)))).sum((1,3)).ravel()
        valid = per_block(np.ones((h,w),np.uint8))
        gt = per_block(mask>127) if mask is not None else np.zeros_like(valid)
        for i,c in enumerate(cuts):
            _,labels,stats,_ = cv2.connectedComponentsWithStats((scores>=c).astype(np.uint8))
            pred = np.bincount(labels.ravel(),valid)
            overlap = np.bincount(labels.ravel(),gt)
            for j,fraction in enumerate(areas):
                keep = stats[:,cv2.CC_STAT_AREA]>=max(6,round(scores.size*fraction))
                keep[0] = False
                p,t = pred[keep].sum(),overlap[keep].sum()
                section[i,j] += (1,int(p>0),int(t>0 and t>=.1*(p+gt.sum()-t)),int(p),int(t))
    options = []
    for i,c in enumerate(cuts):
        for j,a in enumerate(areas):
            negatives = [totals["bsds","original"]+totals["bsds","reexport"],
                         totals["casia","original"]+totals["casia","reexport"],
                         totals["matched_jpeg","original"],totals["repetitions","original"]]
            if any(n[i,j,1]>.01*n[i,j,0] for n in negatives):
                continue
            pos = [totals[ds,k][i,j] for ds,k in (("casia","splice"),("bsds","splice"),("bsds","brightness"))]
            # Balance the two splice sources, favoring independently created edits.
            points = 2*pos[0][2]/pos[0][0]+sum(row[2]/row[0] for row in pos[1:])
            precision = sum(row[4] for row in pos)/max(1,sum(row[3] for row in pos))
            options.append((points,precision,-sum(n[i,j,1] for n in negatives),float(c),a))
    _,_,_,settings["trace"],settings["trace_fraction"] = max(options)
    (model_dir/"local-edits.json").write_text(json.dumps(settings,indent=2))
    tallies = {k:{"images":len(rows),"flagged":int(sum(
        le.paint(shape,sig,settings["trace"],settings["seam"],settings["trace_fraction"]).any() for shape,sig in rows))}
        for k,rows in controls.items()}
    (args.out/"additional-controls.json").write_text(json.dumps({"initial":initial,"final":settings,
                                                                 "controls":tallies},indent=2))
    print("Final thresholds",settings,flush=True)


if __name__=="__main__":
    main()
