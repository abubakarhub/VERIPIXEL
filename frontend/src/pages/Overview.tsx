import { useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { Activity, ArrowUpRight, BarChart3, ChevronLeft, ChevronRight, Copy, FileImage, FlaskConical, FolderOpen, Images, Plus, Scan, ScanLine } from "lucide-react";
import type { HistoryEntry, Sample } from "../types";
import type { Route } from "../navigation";
import launch from "../../../samples/rocket.jpg";

const workflows = [
  {id:"copy",title:"Copy-Move Lab",detail:"Compare SIFT and ORB matches across an image.",icon:Copy,color:"mint"},
  {id:"simulator",title:"Manipulation Simulator",detail:"Create controlled edits with a known ground truth.",icon:FlaskConical,color:"violet"},
  {id:"benchmark",title:"Benchmark",detail:"Measure accuracy, localization and processing time.",icon:BarChart3,color:"orange"},
] as const;
interface Props {
  samples:Sample[];history:HistoryEntry[];loading:boolean;error:string;onRefresh:()=>void;
  onRoute:(r:Route)=>void;onNew:()=>void;onSample:(s:Sample)=>void;onOpen:(id:string)=>void;
}
export default function Overview({samples,history,loading,error,onRefresh,onRoute,onNew,onSample,onOpen}:Props) {
  const [index,setIndex] = useState(0);
  const reduceMotion=useReducedMotion();
  const transition={duration:reduceMotion ? 0 : .25};
  const selected = index % Math.max(samples.length,1);
  const sample = samples[selected];
  const step = (n:number)=>setIndex((selected+n+samples.length)%samples.length);
  return <section className="vp-overview" aria-label="Workspace overview">
    <header className="vp-page-heading"><div><h1>Workspace overview</h1><p>Your local workspace for image forensics and tamper localization.</p></div>
      <button className="vp-primary" onClick={onNew}><Plus size={18}/>New analysis</button></header>
    <section className="vp-sample" aria-label="Featured sample image">
      <div className="vp-sample-photo" aria-hidden="true">
        <AnimatePresence initial={false}>
          <motion.img key={sample?.id ?? "rocket"} src={sample?.url ?? launch} alt=""
            initial={{opacity:0,scale:reduceMotion ? 1 : 1.025}} animate={{opacity:1,scale:1}}
            exit={{opacity:0}} transition={transition}/>
        </AnimatePresence>
        <div className="vp-scan-grid"/><div className="vp-frame"><i/><i/><i/><i/>
          <motion.span key={sample?.id ?? "rocket"} initial={reduceMotion ? false : {top:"10%",opacity:0}}
            animate={{top:"61%",opacity:1}} transition={{duration:reduceMotion ? 0 : .55,ease:"easeOut"}}/></div>
      </div>
      <div className="vp-sample-info">
        <div className="vp-image-kicker"><Images size={15}/>{sample?.known_ai ? "Known AI-generated" :
          sample?.known_edit ? "Confirmed edit" : "Sample library"}</div>
        <motion.div key={sample?.id ?? "rocket"} initial={reduceMotion ? false : {opacity:0,y:5}} animate={{opacity:1,y:0}} transition={transition}>
          <h2>{sample?.name ?? "Launchpad at dusk"}</h2><p>{sample?.description ?? "Inspect the original Falcon 9 launch photo."}</p>
        </motion.div>
        <button className="vp-sample-action" disabled={!sample} onClick={()=>sample && onSample(sample)}><ScanLine size={17}/>Inspect sample</button>
      </div>
      <div className="vp-sample-bottom"><span><FileImage size={13}/>{sample?.filename ?? "rocket.jpg"}{sample && <><b> / </b>{sample.width} × {sample.height}</>}</span>
        {samples.length>1 && <div className="vp-slide-controls">
          <div className="vp-filmstrip" role="group" aria-label="Choose a sample photograph">
            {samples.map((entry,i)=><button key={entry.id} aria-label={`Preview ${entry.name}`}
              aria-pressed={i===selected} onClick={()=>setIndex(i)}>
              <img src={entry.url} alt=""/>
            </button>)}
          </div>
          <button aria-label="Previous sample" onClick={()=>step(-1)}><ChevronLeft size={16}/></button>
          <span aria-live="polite">{selected+1} <em>/</em> {samples.length}</span>
          <button aria-label="Next sample" onClick={()=>step(1)}><ChevronRight size={16}/></button></div>}
      </div>
    </section>
    <section aria-labelledby="lab-heading"><div className="vp-section-heading"><h2 id="lab-heading">Laboratory tools</h2></div>
      <div className="vp-tool-grid">{workflows.map(({id,title,detail,icon:Icon,color})=><button key={id} className={"vp-tool vp-tool-"+color} onClick={()=>onRoute(id)}>
        <div className="vp-tool-top"><span className="vp-tool-icon"><Icon size={21} strokeWidth={1.7}/></span><ArrowUpRight size={16} className="vp-tool-arrow"/></div>
        <h3>{title}</h3><p>{detail}</p></button>)}</div></section>
    <section aria-labelledby="recent-heading" className="vp-recent"><div className="vp-section-heading"><h2 id="recent-heading">Recent analyses</h2>
      <button className="vp-text-action" onClick={()=>onRoute("reports")}>View reports <ChevronRight size={15}/></button></div>
      <div className="vp-recent-panel">
        {!error && !loading && history.length>0 && <dl className="vp-history-stats">
          <div><dt>Saved cases</dt><dd>{history.length}</dd></div>
          <div><dt>Moderate or high evidence</dt><dd>{history.filter(h=>["moderate","high"].includes(h.status)).length}</dd></div>
          <div><dt>Mean analysis time</dt><dd>{(history.reduce((a,h)=>a+h.elapsed_ms,0)/history.length/1000).toFixed(2)} s</dd></div>
        </dl>}
        {error ? <div className="vp-empty"><Activity size={24}/><div><h3>Case history unavailable</h3><p>{error}</p></div><button className="vp-outline" onClick={onRefresh}>Retry</button></div>
          : loading ? <div className="vp-empty" role="status"><Scan size={24}/>Loading recent analyses…</div>
          : !history.length ? <div className="vp-empty"><span className="vp-empty-icon"><FolderOpen size={22}/></span><div><h3>No analyses yet</h3><p>Upload an image or inspect a sample to start your case history.</p></div></div>
          : history.slice(0,4).map(h=><button key={h.id} className="vp-case" onClick={()=>onOpen(h.id)}>
            <img src={h.thumbnail_url} alt=""/><span><strong>{h.filename}</strong><small>{h.width} × {h.height} px <b>·</b> {new Date(h.created_at).toLocaleString(undefined,{day:"numeric",month:"short",hour:"2-digit",minute:"2-digit"})}</small></span>
            <em>{h.status.replace(/_/g," ")}</em><ChevronRight size={16}/></button>)}
      </div>
    </section>
  </section>;
}
