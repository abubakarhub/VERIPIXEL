import { useEffect, useState } from "react";
import { Activity, ArrowUpRight, ChevronDown, FileImage, Fingerprint, LocateFixed, ScanLine } from "lucide-react";
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import "./detector-lab.css";

type Mode = "copy" | "forensic";
type Method = "sift" | "orb" | "ela" | "noise" | "dct";
type Detector = {
  score: number | null; applicable: boolean; explanation: string; elapsed_ms: number;
  features: Record<string, unknown>; parameters: Record<string, unknown>; regions?: unknown;
};
type Case = {
  id: string; filename: string; width: number; height: number; preview_url: string;
  maps: Record<string, string>; detectors: Record<string, Detector>;
  histogram: number[]; metadata: Record<string, unknown>;
};
type Props = { analysis: Case | null; mode: Mode; onAnalyze: () => void };
type Region = { box_a: number[]; box_b: number[]; inliers: number };
const names: Record<Method, string> = {sift:"SIFT", orb:"ORB", ela:"ELA residual", noise:"Noise", dct:"DCT"};
const methods: Record<Mode, Method[]> = {copy:["sift","orb"], forensic:["ela","noise","dct"]};
const measure = (s: number | null) => s == null ? "Unavailable" : (s * 100).toFixed(1);
const title = (s: string) => s.replace(/_/g, " ").replace(/^./, c => c.toUpperCase());
function format(value: unknown): string {
  if (typeof value === "number") return value.toLocaleString(undefined, { maximumFractionDigits: 3 });
  if (Array.isArray(value)) return value.map(format).join(", ");
  if (typeof value === "boolean") return value ? "Yes" : "No";
  return value == null ? "Unavailable" : String(value);
}
function Properties({entries}: {entries: [string, unknown][]}) {
  return <dl className="dl-props">{entries.map(([label,value]) => <div key={label}>
    <dt>{title(label)}</dt><dd>{format(value)}</dd>
  </div>)}</dl>;
}

function Metadata({item}: {item: Case}) {
  const [revealed, setRevealed] = useState(false);
  const [gps, setGps] = useState<{latitude: number; longitude: number} | null>(null);
  const [state, setState] = useState<"idle" | "loading" | "error" | "done">("idle");
  useEffect(() => {
    if (!revealed) return;
    const abort = new AbortController();
    setState("loading"); setGps(null);
    fetch(`/api/analysis/${encodeURIComponent(item.id)}/metadata?reveal_gps=true`, {signal:abort.signal, cache:"no-store"})
      .then(async response => {
        if (!response.ok) throw new Error();
        const result = await response.json();
        if (!abort.signal.aborted) {
          setGps(result.gps ?? null); setState("done");
        }
      }).catch(() => { if (!abort.signal.aborted) setState("error"); });
    return () => abort.abort();
  }, [revealed, item.id]);
  const meta = item.metadata;
  const fields = ["camera_make","camera_model","date_time_original","date_time_digitized","date_time","software","orientation"];
  return <section className="dl-panel dl-info"><h2>File metadata</h2>
    <p className="dl-muted">Metadata provides context and is excluded from scoring.</p>
    {meta.has_exif ? <Properties entries={fields.filter(k => meta[k] != null).map(k=>[k,meta[k]])}/>
      : <p className="dl-notice">This image contains no EXIF record.</p>}
    <Properties entries={[["dimensions", `${item.width} × ${item.height} px`],["color_mode",meta.color_mode]]}/>
    {meta.gps_present === true && <div className="dl-location">
      <button className="dl-secondary" onClick={() => {setRevealed(!revealed);setGps(null);}}>
        <LocateFixed size={15}/>{revealed ? "Hide GPS coordinates" : "Reveal GPS coordinates"}
      </button>
      {revealed && <p aria-live="polite">{state === "error" ? "Location could not be retrieved. Hide and reveal to retry."
        : state === "loading" ? "Reading GPS coordinates…" : gps ? `${gps.latitude}°, ${gps.longitude}°` : "No readable GPS coordinates."}</p>}
    </div>}
  </section>;
}

function Histogram({values}: {values: number[]}) {
  const data = Array.from({length:32}, (_,i) => ({range:`${i*8}–${i*8+7}`,
    pixels:values.slice(i*8,i*8+8).reduce((s,n)=>s+n,0)}));
  const total = values.reduce((s,n)=>s+n,0);
  const mean = total ? values.reduce((s,n,i)=>s+i*n,0)/total : 0;
  return <section className="dl-panel dl-info"><h2>Luminance histogram</h2>
    <p className="dl-muted">Grayscale intensity from shadow to highlight. Mean {mean.toFixed(1)} / 255.</p>
    <div className="dl-chart" role="img" aria-label={`Luminance distribution across 32 bins. Mean ${mean.toFixed(1)} out of 255.`}>
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={data} margin={{top:8,right:10,left:0,bottom:0}}>
          <CartesianGrid vertical={false} stroke="currentColor" strokeOpacity={.12}/>
          <XAxis dataKey="range" ticks={["0–7","64–71","128–135","192–199","248–255"]} tickLine={false} axisLine={false} tick={{fontSize:10,fill:"currentColor"}}/>
          <YAxis width={42} tickLine={false} axisLine={false} tick={{fontSize:10,fill:"currentColor"}} tickFormatter={v=>v>=1000?`${Math.round(v/1000)}k`:String(v)}/>
          <Tooltip contentStyle={{background:"#112a33",border:"1px solid #54666b",color:"#fff",borderRadius:6}} itemStyle={{color:"#a2ecda"}}/>
          <Area type="linear" dataKey="pixels" name="Pixels" stroke="#3bb99e" strokeWidth={2} fill="#3bb99e" fillOpacity={.2} isAnimationActive={false}/>
        </AreaChart>
      </ResponsiveContainer>
    </div>
    <details className="dl-settings"><summary>Intensity counts <ChevronDown size={15}/></summary>
      <div className="dl-table-wrap dl-bin-table"><table><thead><tr><th scope="col">Intensity</th><th scope="col">Pixels</th></tr></thead>
        <tbody>{data.map(bin=><tr key={bin.range}><td>{bin.range}</td><td>{bin.pixels.toLocaleString()}</td></tr>)}</tbody></table></div></details>
  </section>;
}

function Inspect({item, mode}: {item: Case; mode: Mode}) {
  const isCopy = mode === "copy";
  const [method,setMethod] = useState<Method>(methods[mode][0]);
  const [view,setView] = useState("evidence");
  const [opacity,setOpacity] = useState(85);
  const [zoom,setZoom] = useState(100);
  const [region,setRegion] = useState<number | null>(null);
  const d = item.detectors[method];
  if (!d) return <p className="dl-notice">This saved analysis has no record for this detector.</p>;
  const regions: Region[] = Array.isArray(d.regions) ? d.regions : [];
  const activeRegion = region == null ? null : regions[region];
  const lines = item.maps[method + "_lines"];
  const map = view === "original" ? undefined : view === "evidence" && isCopy && lines ? lines : item.maps[method];
  const selectedKeys = isCopy ? ["keypoints","candidates","inliers","verified_groups","periodic_hypotheses_rejected"] :
    Object.keys(d.features).filter(key => !Array.isArray(d.features[key]));
  function choose(m: Method) {
    setMethod(m); setRegion(null); setView("evidence");
  }
  return <>
    <div className="dl-methods" role="group" aria-label="Choose detector">{methods[mode].map(m=>{
      const det = item.detectors[m];
      return <button key={m} onClick={()=>choose(m)} aria-pressed={method===m} disabled={!det}>
        <div className="dl-method-top"><span>{names[m]}</span><i/></div>
        <div className="dl-method-data">{measure(det?.score ?? null)}
          {det?.score!=null && <small> / 100</small>}</div>
        <span className="dl-method-note">{isCopy ? `${det?.features.inliers ?? 0} verified inliers` : det?.applicable ? "Evidence score" : "Exploratory or unavailable"}</span>
      </button>;
    })}</div>
    <div className="dl-inspection">
      <section className="dl-panel dl-viewer"><div className="dl-panel-head"><h2><ScanLine size={17}/> Evidence viewer</h2>
        <select aria-label="Evidence view" value={view} onChange={e=>setView(e.target.value)}>
          <option value="evidence">{isCopy ? (lines ? "Keypoint matches" : "Matched support") : names[method] + " map"}</option>
          {isCopy && lines && <option value="support">Matched support</option>}
          <option value="original">Original image</option>
        </select></div>
        <div className="dl-viewport" tabIndex={0} aria-label="Scrollable image viewer">
          <div className="dl-stage" style={{width:`${zoom}%`,aspectRatio:`${item.width} / ${item.height}`}}>
            <img src={item.preview_url} alt={item.filename}/>
            {map && <img src={map} alt={isCopy ? "Matched feature evidence" : names[method]+" evidence"} style={{opacity:opacity/100}}/>}
            {activeRegion && [activeRegion.box_a,activeRegion.box_b].map(([x,y,w,h],i)=><span className="dl-box" key={i}
              style={{left:`${100*x/item.width}%`,top:`${100*y/item.height}%`,width:`${100*w/item.width}%`,height:`${100*h/item.height}%`}}><b>{i===0?"A":"B"}</b></span>)}
          </div>
        </div>
        <div className="dl-adjust"><label>Overlay <output>{opacity}%</output>
          <input type="range" min={0} max={100} value={opacity} disabled={!map} onChange={e=>setOpacity(+e.target.value)}/></label>
          <label>Zoom <output>{zoom}%</output><input type="range" min={100} max={300} step={10} value={zoom} onChange={e=>setZoom(+e.target.value)}/></label></div>
      </section>
      <section className="dl-panel dl-info"><div className="dl-reading"><h2>{names[method]} findings</h2><Activity size={17}/></div>
        <p className="dl-explanation">{d.explanation}</p>
        <Properties entries={selectedKeys.map(key=>[key,d.features[key]])}/>
        <Properties entries={[["processing_time",`${d.elapsed_ms.toFixed(1)} ms`]]}/>
        <details className="dl-settings"><summary>Detector parameters <ChevronDown size={15}/></summary>
          <Properties entries={Object.entries(d.parameters)}/></details>
      </section>
    </div>
    {isCopy ? <section className="dl-panel dl-info"><h2>Matched regions</h2>
      {regions.length>0 ? <><p className="dl-muted">Select a pair to locate its approximate bounds. Coordinates refer to the encoded image. Either region could be the source.</p>
        <div className="dl-table-wrap"><table><thead><tr><th>Pair</th><th>Region A (x, y, w, h)</th><th>Region B (x, y, w, h)</th><th>Inliers</th></tr></thead>
          <tbody>{regions.map((r,i)=><tr key={i}><td><button aria-pressed={region===i} className="dl-pair" onClick={()=>setRegion(region===i?null:i)}>Pair {i+1}</button></td>
            <td>{r.box_a.join(", ")}</td><td>{r.box_b.join(", ")}</td><td>{r.inliers}</td></tr>)}</tbody></table></div></>
        : <p className="dl-notice">No region pairs passed the {names[method]} geometric checks.</p>}
      </section> : <div className="dl-secondary-grid"><Histogram values={item.histogram}/><Metadata item={item}/></div>}
  </>;
}

export default function DetectorLab({analysis,mode,onAnalyze}: Props) {
  const copy = mode==="copy";
  return <section className="detector-lab">
    <header className="dl-header"><div><h1>{copy?"Copy-Move Lab":"Forensic Analysis"}</h1>
      <p>{copy?"Compare SIFT and ORB matches within one image.":"Inspect recompression, local noise and frequency evidence."}</p></div>
      {analysis && <button className="dl-secondary" onClick={onAnalyze}>Analyze image <ArrowUpRight size={15}/></button>}
    </header>
    {analysis ? <><div className="dl-source"><FileImage size={15}/><strong>{analysis.filename}</strong>
      <span>{analysis.width} × {analysis.height} px</span></div>
      <Inspect key={analysis.id+mode} item={analysis} mode={mode}/></>
      : <div className="dl-empty dl-panel"><Fingerprint size={39} strokeWidth={1.3}/><h2>No image selected</h2>
        <p>{copy?"Analyze an image to inspect its matched features and regions.":"Analyze an image to inspect its forensic maps and metadata."}</p>
        <button className="dl-primary" onClick={onAnalyze}>Analyze an image <ArrowUpRight size={16}/></button></div>}
  </section>;
}
