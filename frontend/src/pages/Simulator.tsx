import { useEffect, useRef, useState } from "react";
import { Crosshair, Download, Images, MousePointer2, Play, SlidersHorizontal, Upload } from "lucide-react";

type Source = {id:string;name:string;filename:string;url:string;width:number;height:number;file?:File;known_edit?:unknown};
type Rect = {x:number;y:number;w:number;h:number};
type Point = {x:number;y:number};
type Mode = "copy-move"|"splice"|"brightness";
type Experiment = {
  before_url:string;truth_url:string;comparison_url:string;family_id:string;
  metrics:{iou:number|null;pixel_f1:number|null};parameters:Record<string,unknown>;
  analysis:{id:string;preview_url:string;original_url:string;filename:string;maps:Record<string,string>};
};
const panel = "rounded-2xl border border-[var(--line,#c6ced6)] bg-[var(--panel,transparent)] p-5 md:p-6";
const field = "w-full min-w-0 rounded-lg border border-[var(--line,#c6ced6)] bg-[var(--panel,transparent)] px-2.5 py-2 text-sm";
const smallLabel = "grid min-w-0 gap-1.5 text-xs font-medium";
const button = "inline-flex items-center justify-center gap-2 rounded-lg bg-[#14766b] px-4 py-2.5 text-sm font-semibold text-white disabled:opacity-50";
function pos(style:number,total:number) {return (100*style/total)+"%";}
function initialRect(s:Source):Rect {
  return {x:Math.floor(s.width*.18),y:Math.floor(s.height*.24),
    w:Math.max(1,Math.floor(s.width*.21)),h:Math.max(1,Math.floor(s.height*.24))};
}

function Canvas({source,rect,dest,target,onRect,onDest}:{source:Source;rect?:Rect;dest?:Point;
  target:"region"|"destination";onRect:(r:Rect)=>void;onDest:(p:Point)=>void}) {
  const start = useRef<Point|null>(null);
  function point(e:React.PointerEvent<HTMLDivElement>):Point {
    const b = e.currentTarget.getBoundingClientRect();
    return {x:Math.max(0,Math.min(source.width-1,Math.floor((e.clientX-b.left)*source.width/b.width))),
      y:Math.max(0,Math.min(source.height-1,Math.floor((e.clientY-b.top)*source.height/b.height)))};
  }
  function drag(p:Point) {
    const a = start.current;
    if (!a) return;
    onRect({x:Math.min(a.x,p.x),y:Math.min(a.y,p.y),w:Math.abs(a.x-p.x)+1,h:Math.abs(a.y-p.y)+1});
  }
  return <div className="relative mx-auto w-full touch-none select-none overflow-hidden rounded-lg bg-[#17252e]"
      style={{aspectRatio:source.width+"/"+source.height,maxWidth:`min(100%, ${420*source.width/source.height}px)`,
        cursor:target==="region"?"crosshair":"pointer"}} aria-label={target==="region"?"Drag to select the source region":"Click to place the destination"}
      onPointerDown={e=>{
        if (e.button!==0) return;
        const p=point(e);e.currentTarget.setPointerCapture(e.pointerId);
        if (target==="region") {start.current=p;drag(p);} else onDest(p);
      }}
      onPointerMove={e=>{if(start.current) drag(point(e));}}
      onPointerUp={e=>{if(start.current) drag(point(e));start.current=null;}}
      onPointerCancel={()=>{start.current=null;}}>
      <img src={source.url} alt={source.name} draggable={false} className="pointer-events-none absolute inset-0 h-full w-full" style={{imageOrientation:"none"}}/>
      {rect && <span className="pointer-events-none absolute border-2 border-solid border-[#52e5b0] bg-[#15c58a]/15" style={{
        left:pos(rect.x,source.width),top:pos(rect.y,source.height),width:pos(rect.w,source.width),height:pos(rect.h,source.height)}}/>}
      {dest && <span className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 text-[#ffb453] drop-shadow-md"
        style={{left:pos(dest.x,source.width),top:pos(dest.y,source.height)}}><Crosshair size={24}/></span>}
    </div>;
}

function numeric(label:string,value:number,update:(value:number)=>void,min:number,max:number,step=1) {
  return <label className={smallLabel} key={label}>{label}<input className={field} type="number" value={Number.isFinite(value)?value:""}
    required min={min} max={max} step={step} onChange={e=>update(e.target.valueAsNumber)}/></label>;
}
async function parseError(response:Response) {
  const info = await response.json().catch(()=>({}));
  return new Error(typeof info.detail==="string" ? info.detail : info.error?.message || "The local service could not process this input.");
}
async function asFile(source:Source) {
  if (source.file) return source.file;
  const r = await fetch(source.url);
  if (!r.ok) throw await parseError(r);
  return new File([await r.blob()],source.filename,{type:r.headers.get("content-type")||"image/png"});
}

export default function Simulator({onOpen}:{onOpen?:(id:string)=>void} = {}) {
  const [samples,setSamples] = useState<Source[]>([]);
  const [base,setBase] = useState<Source|null>(null);
  const [donor,setDonor] = useState<Source|null>(null);
  const [mode,setMode] = useState<Mode>("copy-move");
  const [rect,setRect] = useState<Rect>({x:0,y:0,w:1,h:1});
  const [dest,setDest] = useState<Point>({x:0,y:0});
  const [place,setPlace] = useState<"region"|"destination">("region");
  const [rotation,setRotation] = useState(0);
  const [scale,setScale] = useState(1);
  const [bright,setBright] = useState(0);
  const [jpeg,setJpeg] = useState("");
  const [result,setResult] = useState<Experiment|null>(null);
  const [view,setView] = useState("comparison");
  const [error,setError] = useState("");
  const [busy,setBusy] = useState(false);
  const [sampleError,setSampleError] = useState("");
  const [loadRevision,setLoadRevision] = useState(0);
  const created = useRef<string[]>([]);
  const revision = useRef({base:0,donor:0});
  useEffect(()=>{
    const abort = new AbortController();
    setSampleError("");
    fetch("/api/samples",{signal:abort.signal}).then(async r=>{if(!r.ok)throw await parseError(r);return r.json();})
      .then((items:Source[])=>{if(abort.signal.aborted) return;setSamples(items);
        setBase(old=>old??items[0]??null);setDonor(old=>old??items[1]??items[0]??null);})
      .catch(e=>{if(!abort.signal.aborted) setSampleError(e.message);});
    return ()=>abort.abort();
  },[loadRevision]);
  useEffect(()=>()=>{for(const url of created.current)URL.revokeObjectURL(url);},[]);
  const source = mode==="splice"?donor:base;
  useEffect(()=>{if(source) setRect(initialRect(source));},[source]);
  useEffect(()=>{if(base) setDest({x:Math.floor(base.width*.58),y:Math.floor(base.height*.57)});},[base]);
  async function chooseFile(which:"base"|"donor",file?:File) {
    if(!file) return;
    const turn=++revision.current[which];
    const url=URL.createObjectURL(file);created.current.push(url);
    try {
      const img=new Image(); img.style.imageOrientation="none"; img.src=url; await img.decode();
      if (revision.current[which]!==turn) return;
      (which==="base"?setBase:setDonor)({id:"upload",name:file.name,filename:file.name,url,
        width:img.naturalWidth,height:img.naturalHeight,file});setError("");
    }catch {setError("Choose a decodable JPEG or PNG image.");}
  }
  function picker(which:"base"|"donor",value:Source|null) {
    const label=which==="base"?"Base image":"Donor image";
    return <div className="flex min-w-0 flex-1 flex-wrap items-end gap-2">
      <label className={smallLabel+" min-w-[150px] flex-1"}>{label}<select className={field} value={value?.id||""}
        onChange={e=>{const item=samples.find(s=>s.id===e.target.value);if(item){revision.current[which]++;
          (which==="base"?setBase:setDonor)(item);}}}>
        {!value && <option value="">Select an image</option>}{value?.id==="upload" && <option value="upload">{value.name}</option>}
        {samples.map(s=><option key={s.id} value={s.id}>{s.name}{s.known_edit ? " (confirmed edit)" : ""}</option>)}</select></label>
      <label className="relative flex cursor-pointer items-center gap-2 overflow-hidden rounded-lg border border-[var(--line,#c6ced6)] px-3 py-2 text-sm focus-within:outline">
        <Upload size={15}/>Upload<input className="absolute inset-0 cursor-pointer opacity-0" aria-label={"Upload "+label.toLowerCase()}
          type="file" accept="image/jpeg,image/png" onChange={e=>{void chooseFile(which,e.target.files?.[0]);e.currentTarget.value="";}}/></label></div>;
  }
  async function submit(event:React.FormEvent) {
    event.preventDefault(); if(!base || !source) return;
    setBusy(true);setError("");
    try {
      const data=new FormData(); data.append("file",await asFile(base));data.append("mode",mode);
      if(mode==="splice" && donor) data.append("donor",await asFile(donor));
      for(const [k,v] of Object.entries(rect)) data.append(k,String(v));
      if(mode!=="brightness"){
        data.append("dest_x",String(dest.x));data.append("dest_y",String(dest.y));
        data.append("rotation",String(rotation));data.append("scale",String(scale));
      }
      data.append("brightness",String(bright)); if(jpeg) data.append("quality",jpeg);
      const response=await fetch("/api/simulate",{method:"POST",body:data});
      if(!response.ok) throw await parseError(response);
      setResult(await response.json());setView("comparison");
    }catch(e){setError(e instanceof Error?e.message:"Simulation failed.");}
    finally{setBusy(false);}
  }
  function changeMode(next:Mode){
    setMode(next);setPlace("region");
    if(next==="brightness" && bright===0) setBright(25);
  }
  const regionCanvas = source && <Canvas source={source} rect={rect} dest={mode==="copy-move"?dest:undefined}
    target={mode==="copy-move"?place:"region"} onRect={setRect} onDest={setDest}/>;
  const rightImage = result && (view==="comparison"?result.comparison_url:view==="truth"?result.truth_url:
    view==="prediction"?result.analysis.maps.fusion:result.analysis.preview_url);
  return <div className="space-y-5">
    <header><h1 className="text-3xl font-semibold tracking-tight">Manipulation simulator</h1>
      <p className="mt-2 text-sm opacity-75">Create a controlled edit and compare the detector heatmap with its ground truth.</p></header>
    <form onSubmit={submit} className="grid items-start gap-5 xl:grid-cols-[minmax(0,1.5fr)_minmax(280px,1fr)]">
      <section className={panel}><div className="mb-4 flex items-center gap-2"><Images size={18}/><h2 className="text-lg font-semibold">Image workspace</h2></div>
        <div className="flex flex-wrap gap-4">{picker("base",base)}{mode==="splice" && picker("donor",donor)}</div>
        {sampleError && <p role="alert" className="mt-3 text-sm">{sampleError} <button type="button" className="underline" onClick={()=>setLoadRevision(x=>x+1)}>Retry samples</button></p>}
        {source && <div className="mt-5"><div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-medium opacity-70">{mode==="splice"?"Donor region":source.name} · {source.width} × {source.height}</span>
          {mode==="copy-move" && <span className="inline-flex rounded-lg border border-[var(--line,#c6ced6)] p-0.5">
            {(["region","destination"] as const).map(tool=><button key={tool} type="button" aria-pressed={place===tool} onClick={()=>setPlace(tool)}
              className={"rounded-md px-2 py-1 text-xs capitalize "+(place===tool?"bg-[#14766b] text-white":"")}>{tool}</button>)}</span>}</div>
          {regionCanvas}</div>}
        {mode==="splice" && base && <div className="mt-4"><p className="mb-2 text-xs font-medium opacity-70">Base destination · {base.width} × {base.height}</p>
          <Canvas source={base} dest={dest} target="destination" onRect={setRect} onDest={setDest}/></div>}
        <p className="mt-3 flex gap-2 text-xs leading-relaxed opacity-75"><MousePointer2 size={14} className="shrink-0"/>
          {mode==="brightness"?"Drag a rectangle over the area to adjust.":mode==="splice"?"Drag a rectangle on the donor image, then click a destination on the base image.":
          "Drag to select the green region. Choose Destination and click to place the orange marker."} You can also enter pixel coordinates.</p>
      </section>
      <section className={panel+" space-y-4"}><div className="flex items-center gap-2"><SlidersHorizontal size={18}/><h2 className="text-lg font-semibold">Transform</h2></div>
        <label className={smallLabel}>Manipulation<select className={field} value={mode} onChange={e=>changeMode(e.target.value as Mode)}>
          <option value="copy-move">Copy-move</option><option value="splice">Splice from a donor</option><option value="brightness">Local brightness</option></select></label>
        {source && <fieldset><legend className="mb-2 text-sm font-semibold">Source rectangle</legend><div className="grid grid-cols-4 gap-2">
          {(["x","y","w","h"] as const).map((key,i)=>numeric(["X","Y","Width","Height"][i],rect[key],v=>setRect(r=>({...r,[key]:v})),
            i<2?0:1,[source.width-1,source.height-1,source.width-rect.x,source.height-rect.y][i]))}</div></fieldset>}
        {base && mode!=="brightness" && <><fieldset><legend className="mb-2 text-sm font-semibold">Destination</legend><div className="grid grid-cols-2 gap-2">
          {numeric("Left (px)",dest.x,v=>setDest(p=>({...p,x:v})),0,base.width-1)}
          {numeric("Top (px)",dest.y,v=>setDest(p=>({...p,y:v})),0,base.height-1)}</div></fieldset>
          <div className="grid grid-cols-2 gap-2">{numeric("Rotation (°)",rotation,setRotation,-360,360)}
            {numeric("Scale",scale,setScale,.1,4,.05)}</div></>}
        <div className="grid grid-cols-2 gap-2">{numeric("Brightness offset",bright,setBright,-255,255)}
          <label className={smallLabel}>Output compression<select className={field} value={jpeg} onChange={e=>setJpeg(e.target.value)}>
            <option value="">Lossless PNG</option>{[50,70,90,100].map(q=><option key={q} value={q}>JPEG · Q{q}</option>)}</select></label></div>
        {error && <p role="alert" className="rounded-md border border-red-400/60 p-2 text-sm">{error}</p>}
        <button type="submit" className={button+" w-full"} disabled={busy||!base||!source}><Play size={15}/>{busy?"Simulating and analyzing…":"Simulate and analyze"}</button>
      </section>
    </form>
    {result && <section aria-live="polite" className={panel}><div className="flex flex-wrap items-start justify-between gap-3"><div>
      <h2 className="text-xl font-semibold">Simulated result</h2><p className="mt-1 text-sm opacity-70">{String(result.parameters.kind)} · {String(result.parameters.mask_convention)} mask</p></div>
      <label className={smallLabel}>Compare with original<select className={field} value={view} onChange={e=>setView(e.target.value)}>
        <option value="comparison">Prediction vs. ground truth</option><option value="after">Edited image</option>
        <option value="truth">Ground-truth mask</option><option value="prediction">Predicted heatmap</option></select></label></div>
      <div className="mt-4 grid gap-4 md:grid-cols-2">{[[result.before_url,"Original"],[rightImage,view==="comparison"?"Overlap":view==="after"?"Edited":view==="truth"?"Ground truth":"Predicted heatmap"]].map(([url,title])=>
        <figure key={title}><img src={url||""} alt={title||""} className="max-h-[350px] w-full rounded-lg bg-[#17252e] object-contain"/>
          <figcaption className="mt-1 text-xs opacity-75">{title}</figcaption></figure>)}</div>
      {view==="comparison" && <div className="mt-3 flex flex-wrap gap-4 text-xs">
        {[["#ed604a","Missed edit"],["#4a90ee","Prediction only"],["#2ad28e","Overlap"]].map(([color,text])=><span key={text} className="inline-flex items-center gap-2"><i className="h-2.5 w-2.5 rounded-full" style={{background:color}}/>{text}</span>)}</div>}
      <div className="mt-5 flex flex-wrap items-center gap-4 text-sm"><strong>IoU {result.metrics.iou?.toFixed(3)??"—"}</strong><strong>Pixel F1 {result.metrics.pixel_f1?.toFixed(3)??"—"}</strong>
        <a className="inline-flex items-center gap-1 underline" href={result.analysis.original_url} download={result.analysis.filename}><Download size={14}/>Edited image</a>
        <a className="underline" href={result.truth_url} download="ground-truth.png">Download mask</a>
        {onOpen && <button onClick={()=>onOpen(result.analysis.id)} className="underline">Inspect analysis</button>}</div>
      <details className="mt-4 text-sm"><summary className="cursor-pointer font-medium">Transformation parameters</summary><pre className="mt-3 overflow-x-auto text-xs">{JSON.stringify(result.parameters,null,2)}</pre></details>
    </section>}
  </div>;
}
