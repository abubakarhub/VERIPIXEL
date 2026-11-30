import { lazy, StrictMode, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { ChevronRight, Menu, Moon, PanelLeft, Sun, X } from "lucide-react";
import Navigation from "./components/Navigation";
import { getJson, parseJson } from "./api";
import { routeFromLocation, routes, type Route } from "./navigation";
import type { Analysis, HistoryEntry, Sample } from "./types";
import Overview from "./pages/Overview";
import Analyze from "./pages/Analyze";
import "./style.css";
import { MotionConfig, motion, useReducedMotion } from "framer-motion";

const DetectorLab = lazy(()=>import("./pages/DetectorLab"));
const Simulator = lazy(()=>import("./pages/Simulator"));
const Benchmark = lazy(()=>import("./pages/Benchmark"));
const Reports = lazy(()=>import("./pages/Reports"));

function App() {
  const reduceMotion = useReducedMotion();
  const [route, setRoute] = useState<Route>(routeFromLocation);
  const [drawer, setDrawer] = useState(false);
  const [theme, setTheme] = useState(()=>localStorage.getItem("veripixel-theme")==="light" ? "light" : "dark");
  const [samples, setSamples] = useState<Sample[]>([]);
  const [entries, setEntries] = useState<HistoryEntry[]>([]);
  const [analysis, setAnalysis] = useState<Analysis|null>(null);
  const [selection, setSelection] = useState<Sample|null>(null);
  const [newFile, setNewFile] = useState(false);
  const [generation, setGeneration] = useState(0);
  const [loading, setLoading] = useState(true);
  const [healthy, setHealthy] = useState<boolean|null>(null);
  const [needsSignIn, setNeedsSignIn] = useState(false);
  const [backendUnconfigured, setBackendUnconfigured] = useState(false);
  const [error, setError] = useState("");
  const [caseError, setCaseError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const openRequest = useRef(0);
  const closeDrawer = useCallback(()=>setDrawer(false),[]);

  useEffect(()=>{
    document.documentElement.dataset.theme=theme;
    document.documentElement.style.colorScheme=theme;
    localStorage.setItem("veripixel-theme",theme);
  },[theme]);
  useEffect(()=>{
    const changed=()=>{setRoute(routeFromLocation());setDrawer(false);window.scrollTo(0,0);};
    window.addEventListener("hashchange",changed);
    return ()=>window.removeEventListener("hashchange",changed);
  },[]);
  useEffect(()=>{
    document.title=`${routes[route]} · VeriPixel`;
    const abort=new AbortController();
    setLoading(true);
    setError("");
    getJson<HistoryEntry[]>("/api/history",abort.signal).then(setEntries)
      .catch((e:Error)=>{if(!abort.signal.aborted)setError(e.message);})
      .finally(()=>{if(!abort.signal.aborted)setLoading(false);});
    return ()=>abort.abort();
  },[route,refresh]);
  useEffect(()=>{
    const abort=new AbortController();
    getJson<Sample[]>("/api/samples",abort.signal).then(setSamples).catch(()=>{});
    fetch("/api/health",{signal:abort.signal,cache:"no-store"}).then(async response=>{
      setBackendUnconfigured(response.headers.get("X-VeriPixel-Backend")==="unconfigured");
      setNeedsSignIn(response.status===401);
      const health=await parseJson<{status:string}>(response);
      setHealthy(health.status==="ok");
    })
      .catch(()=>{if(!abort.signal.aborted)setHealthy(false);});
    return ()=>abort.abort();
  },[refresh]);
  useEffect(()=>{
    const id=sessionStorage.getItem("veripixel-case");
    if(!id)return;
    const abort=new AbortController();
    const request=openRequest.current;
    getJson<Analysis>(`/api/analysis/${id}`,abort.signal).then(a=>{
      if(!abort.signal.aborted && openRequest.current===request)setAnalysis(a);
    }).catch(()=>{if(!abort.signal.aborted && openRequest.current===request)sessionStorage.removeItem("veripixel-case");});
    return ()=>abort.abort();
  },[]);

  function navigate(next:Route) {
    setDrawer(false);
    setRoute(next);
    if(routeFromLocation()!==next || !location.hash)location.hash=next;
    window.scrollTo(0,0);
  }
  function remember(a:Analysis) {
    setAnalysis(a);setSelection(null);setNewFile(false);
    sessionStorage.setItem("veripixel-case",a.id);
    setRefresh(v=>v+1);
  }
  async function openCase(id:string) {
    const request=++openRequest.current;
    setCaseError("");
    try {
      const a=await getJson<Analysis>(`/api/analysis/${id}`);
      if(request!==openRequest.current)return;
      remember(a);setGeneration(v=>v+1);navigate("analyze");
    } catch(e) {if(request===openRequest.current)setCaseError(e instanceof Error?e.message:"Case could not be opened.");}
  }
  function start(sample:Sample|null=null) {
    openRequest.current++;
    setCaseError("");setSelection(sample);setNewFile(true);setGeneration(v=>v+1);navigate("analyze");
  }
  function deleted(id:string) {
    if(id===analysis?.id){setAnalysis(null);sessionStorage.removeItem("veripixel-case");}
    setRefresh(v=>v+1);
  }

  return <div className="vp-app">
    <a className="vp-skip" href="#main-workarea" onClick={e=>{e.preventDefault();document.getElementById("main-workarea")?.focus();}}>Skip to content</a>
    <Navigation current={route} open={drawer} onClose={closeDrawer} onRoute={navigate}/>
    <div className="vp-shell"><header className="vp-topbar">
      <button className="vp-mobile-menu vp-icon-button" aria-label="Open navigation" onClick={()=>setDrawer(true)}><Menu size={20}/></button>
      <div className="vp-crumb"><PanelLeft size={16}/><span>Workspace</span><ChevronRight size={13}/><strong>{routes[route]}</strong></div>
      <div className="vp-top-actions">{needsSignIn
        ? <a className="vp-online" href="/api/sign-in">Sign in to VeriPixel</a>
        : <span className={`vp-online ${healthy===false?"offline":""}`} role="status"><i/>{backendUnconfigured?"Backend setup required":healthy===null?"Connecting":healthy?"Engine online":"Engine offline"}</span>}
        <button className="vp-icon-button" aria-label={`Switch to ${theme==="dark"?"light":"dark"} theme`} title="Switch theme" onClick={()=>setTheme(theme==="dark"?"light":"dark")}>{theme==="dark"?<Sun size={17}/>:<Moon size={17}/>}</button></div>
    </header>
    <main id="main-workarea" className="vp-content" tabIndex={-1}>
      {backendUnconfigured && <div className="vp-alert" role="status">Connect a private Vercel Blob store, set VERIPIXEL_ACCESS_PASSWORD and redeploy to enable image analysis and reports.</div>}
      {caseError && <div className="vp-alert" role="alert">{caseError}<button aria-label="Dismiss message" onClick={()=>setCaseError("")}><X size={16}/></button></div>}
      <Suspense fallback={<p role="status">Opening workspace…</p>}>
      <motion.div key={route} className="vp-page" initial={reduceMotion ? false : {opacity:0,y:7}}
        animate={{opacity:1,y:0}} transition={{duration:reduceMotion ? 0 : .20,ease:[.22,1,.36,1]}}>
      {route==="overview" && <Overview samples={samples} history={entries} loading={loading} error={error} onRefresh={()=>setRefresh(v=>v+1)} onRoute={navigate} onNew={()=>start()} onSample={start} onOpen={openCase}/>}
      {route==="analyze" && <Analyze key={generation} analysis={newFile?null:analysis} samples={samples} selectedSample={selection} onAnalyzed={remember} onInspect={navigate}/>}
      {(route==="copy" || route==="forensic") && <DetectorLab key={route+String(analysis?.id)} analysis={analysis} mode={route} onAnalyze={()=>start()}/>}
      {route==="simulator" && <Simulator onOpen={openCase}/>}
      {route==="benchmark" && <Benchmark/>}
      {route==="reports" && <Reports onOpen={openCase} onDeleted={deleted}/>}
      </motion.div>
      </Suspense>
    </main></div>
  </div>;
}

createRoot(document.getElementById("root")!).render(<StrictMode><MotionConfig reducedMotion="user"><App/></MotionConfig></StrictMode>);
