import { useEffect, useState } from "react";
import { Activity, ArrowDownToLine, ChartNoAxesCombined, FlaskConical, LoaderCircle, Play } from "lucide-react";

type Metric = {
  n: number; n_total: number; n_masks: number; coverage: number; threshold: number;
  accuracy: number | null; precision: number | null; recall: number | null; f1: number | null;
  fpr: number | null; roc_auc: number | null; iou: number | null; pixel_f1: number | null;
  latency_ms: number | null; confusion_matrix: number[][];
};
type Result = {
  dataset: string; profile: string; seed: number; counts: Record<string, number>;
  metrics: Record<string, Metric>; elapsed_s: number; training: string;
  threshold_policy?: { max_validation_fpr: number };
};
type Job = {
  id: string; status: "queued" | "running" | "completed" | "failed"; progress: number;
  message: string; result: Result | null; downloads: Record<string,string>;
};

const names: Record<string,string> = { sift:"SIFT", orb:"ORB", ela:"ELA", noise:"Noise", dct:"DCT",
  fusion:"Weighted fusion", logistic:"Logistic regression", forest:"Random forest" };
const format = (value?: number | null) => value == null ? "—" : value.toFixed(3);
const card = "rounded-2xl border border-[var(--line,#dce2e7)] bg-[var(--panel,transparent)] p-5 md:p-6";
const control = "rounded-lg border border-[var(--line,#c6ced6)] bg-[var(--panel,transparent)] px-3 py-2 text-sm";
const action = "inline-flex items-center justify-center gap-2 rounded-lg bg-[#14766b] px-4 py-2.5 font-semibold text-white hover:bg-[#0c5d55] disabled:opacity-50";
async function readJob(url:string, options?:RequestInit): Promise<Job|null> {
  const response = await fetch(url, options);
  if (!response.ok) {
    const error = await response.json().catch(()=>({}));
    throw new Error(typeof error.detail === "string" ? error.detail : "The benchmark service could not complete this request.");
  }
  return response.json();
}

export default function Benchmark() {
  const [job,setJob] = useState<Job|null>(null);
  const [profile,setProfile] = useState("quick");
  const [seed,setSeed] = useState(42);
  const [train,setTrain] = useState(false);
  const [loading,setLoading] = useState(true);
  const [starting,setStarting] = useState(false);
  const [error,setError] = useState("");
  const [view,setView] = useState("classification");
  const [chart,setChart] = useState("roc.png");
  const [reload,setReload] = useState(0);
  useEffect(()=>{
    const abort = new AbortController();
    setLoading(true);
    setError("");
    readJob("/api/benchmark/latest",{signal:abort.signal}).then(setJob).catch(e=>{
      if (!abort.signal.aborted) setError(e.message);
    }).finally(()=>{ if (!abort.signal.aborted) setLoading(false); });
    return ()=>abort.abort();
  },[reload]);
  const active = job?.status === "queued" || job?.status === "running";
  const recorded = job?.id === "published-quick";
  useEffect(()=>{
    if (!active || !job) return;
    const abort = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const fresh = await readJob("/api/benchmark/"+job.id,{signal:abort.signal});
        if (abort.signal.aborted) return;
        setJob(fresh); setError("");
        if (fresh?.status === "running" || fresh?.status === "queued") timer = setTimeout(poll,1000);
      } catch (e) {
        if (abort.signal.aborted) return;
        setError(e instanceof Error ? e.message : "Connection interrupted. Retrying…");
        timer = setTimeout(poll,2500);
      }
    };
    timer = setTimeout(poll,750);
    return ()=>{abort.abort();clearTimeout(timer);};
  },[active,job?.id]);

  async function start(event:React.FormEvent) {
    event.preventDefault(); setStarting(true); setError("");
    try {
      setJob(await readJob("/api/benchmark",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({profile,seed,train_models:train})}));
    } catch(e) {setError(e instanceof Error ? e.message : "Unable to start this run.");}
    finally {setStarting(false);}
  }
  const result = job?.result;
  const matrix = result?.metrics.fusion?.confusion_matrix;
  const charts = [
    ["roc.png","ROC curves"], ["confusion_matrix.png","Confusion matrices"],
    ["performance.png","F1 and latency"],
  ].filter(([file])=>job?.downloads[file]);
  const chartFile = charts.some(([file])=>file===chart) ? chart : charts[0]?.[0];
  const downloadNames: Record<string,string> = {"records.csv":"Per-image CSV","summary.json":"Summary JSON",
    "confusion_matrix.png":"Confusion matrices","roc.png":"ROC curves","performance.png":"Performance chart",
    "model-logistic.json":"Logistic model","model-forest.json":"Forest model","records.jsonl":"Per-image JSONL"};
  return <div className="space-y-5">
    <header><h1 className="text-3xl font-semibold tracking-tight">Benchmark</h1>
      <p className="mt-2 text-sm opacity-75">Evaluate detector performance on labeled images and held-out image families.</p></header>
    <form onSubmit={start} className={card}>
      <div className="mb-5 flex items-center gap-3"><FlaskConical size={20}/><h2 className="text-lg font-semibold">Synthetic experiment</h2></div>
      <div className="flex flex-wrap items-end gap-4">
        <label className="grid gap-1.5 text-sm">Experiment profile<select className={control} value={profile}
          onChange={e=>setProfile(e.target.value)}><option value="quick">Quick · 36 images</option>
          <option value="full">Full factorial · 3,168 images</option></select></label>
        <label className="grid gap-1.5 text-sm">Seed<input className={control+" w-32"} type="number" required min={0} max={2147483647}
          value={Number.isFinite(seed)?seed:""} onChange={e=>setSeed(e.target.valueAsNumber)}/></label>
        <label className="flex items-center gap-2 pb-2 text-sm"><input type="checkbox" checked={train} onChange={e=>setTrain(e.target.checked)}/> Train fusion models</label>
        <button type="submit" className={action+" ml-auto"} disabled={recorded || active || starting || loading}>
          {active || starting ? <LoaderCircle size={16} className="animate-spin"/> : <Play size={16}/>}
          {recorded ? "Recorded benchmark" : active ? "Running experiment" : starting ? "Starting…" : "Run benchmark"}</button>
      </div>
      <p className="mt-4 text-sm opacity-70">{profile==="quick" ? "Twelve scene families include clean controls, repeated textures, copy-move edits and splices." :
        "The full sweep crosses two resolutions with four JPEG qualities, four rotations and four manipulated areas. You can continue using the dashboard during the run."}</p>
    </form>
    {error && <div role="alert" className={card}><p>{error}</p><button className="mt-2 underline" onClick={()=>setReload(r=>r+1)}>Reconnect</button></div>}
    {(loading || active || job?.status === "failed") && <section className={card} role="status">
      <div className="flex items-center gap-2 font-medium"><Activity size={18}/>{loading ? "Checking local runs…" : job?.message}</div>
      {active && <progress className="mt-3 w-full accent-teal-700" value={job?.progress} max={1} aria-label="Experiment progress"/>}</section>}
    {!loading && !job && !error && <section className={card+" py-10 text-center"}><ChartNoAxesCombined size={28} className="mx-auto opacity-65"/>
      <h2 className="mt-3 font-semibold">No completed run</h2><p className="mt-1 text-sm opacity-70">Run an experiment to measure accuracy, localization and processing time.</p></section>}
    {result && <>
      <section className={card}>
        <div className="flex flex-wrap items-start justify-between gap-3"><div><h2 className="text-xl font-semibold">Held-out results</h2>
          <p className="mt-1 text-sm opacity-75">{result.dataset} · {result.profile} · seed {result.seed} · {result.elapsed_s?.toFixed(1)} s</p></div>
          <div className="flex gap-1 rounded-lg border border-[var(--line,#c6ced6)] p-1">
            {["classification","localization"].map(key=><button key={key} type="button" aria-pressed={view===key}
              onClick={()=>setView(key)} className={"rounded-md px-3 py-1.5 text-sm capitalize "+(view===key?"bg-[#14766b] text-white":"")}>{key}</button>)}
          </div></div>
        <div className="my-5 grid grid-cols-2 gap-3 sm:grid-cols-4">
          {[["Image families","families"],["Train images","train"],["Validation images","validation"],["Test images","test"]].map(([label,key])=>
            <div key={key} className="rounded-lg border border-[var(--line,#c6ced6)] px-3 py-2.5">
              <div className="text-xs opacity-70">{label}</div><div className="mt-1 text-xl font-semibold tabular-nums">{result.counts[key]}</div></div>)}
        </div>
        {matrix && view==="classification" && <p className="mb-4 text-sm">
          Weighted fusion flagged <strong>{matrix[0][1]} of {matrix[0][0]+matrix[0][1]}</strong> scored clean images
          and caught <strong>{matrix[1][1]} of {matrix[1][0]+matrix[1][1]}</strong> scored edits.
        </p>}
        <div className="overflow-x-auto"><table className="w-full whitespace-nowrap text-left text-sm">
          <thead className="border-b border-[var(--line,#c6ced6)]"><tr>{(view==="classification"?
            ["Algorithm","Scored","Accuracy","Precision","Recall","F1","FPR","ROC-AUC"]:
            ["Algorithm","Aligned masks","Mean IoU","Pixel F1","Latency (ms)"]).map(c=><th scope="col" className="px-2 py-2 font-medium" key={c}>{c}</th>)}</tr></thead>
          <tbody>{Object.entries(result.metrics).map(([key,m])=><tr className="border-b border-[var(--line,#c6ced6)]" key={key}>
            <th scope="row" className="px-2 py-3 font-medium">{names[key]||key}</th>
            {(view==="classification" ? [`${m.n}/${m.n_total}`,format(m.accuracy),format(m.precision),format(m.recall),format(m.f1),format(m.fpr),format(m.roc_auc)] :
              [m.n_masks,format(m.iou),format(m.pixel_f1),m.latency_ms==null?"—":m.latency_ms.toFixed(1)]).map((v,i)=><td className="px-2 py-3 tabular-nums" key={i}>{v}</td>)}</tr>)}</tbody>
        </table></div>
        <p className="mt-4 text-xs leading-relaxed opacity-75">{view==="classification" ? (result.threshold_policy
          ? `Cutoffs maximize validation recall with at most ${(100*result.threshold_policy.max_validation_fpr).toFixed(0)}% of scored validation controls flagged. The table reports outcomes on held-out families.`
          : "This run used validation F1 to select its cutoff. The table reports outcomes on held-out families.") :
          "Overlap uses available aligned masks and a fixed map threshold of 128/255. Copy-move ground truth includes both regions in the synthetic dataset. Trained image classifiers have no spatial map."}</p>
      </section>
      {chartFile && <section className={card}><div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-lg font-semibold">Performance plots</h2>
        <label className="inline-flex items-center gap-2 text-sm">Plot<select className={control}
          value={chartFile} onChange={e=>setChart(e.target.value)}>
          {charts.map(([file,label])=><option value={file} key={file}>{label}</option>)}</select></label></div>
        <figure className="mt-4 rounded-lg border border-[var(--line,#c6ced6)] bg-white p-2">
          <img key={job.id+chartFile} src={job.downloads[chartFile]}
            alt={`${charts.find(([file])=>file===chartFile)?.[1]} for the ${result.dataset} held-out test split`}
            className="mx-auto max-h-[480px] w-full object-contain"/></figure>
      </section>}
      <section className={card}><h2 className="text-lg font-semibold">Experiment files</h2>
        <div className="mt-4 flex flex-wrap gap-2">{Object.entries(job.downloads).map(([key,url])=><a key={key} href={url}
          className={control+" inline-flex items-center gap-2 hover:underline"} download><ArrowDownToLine size={15}/>{downloadNames[key]||key}</a>)}</div></section>
    </>}
    <details className={card}><summary className="cursor-pointer font-medium">Evaluate a local dataset</summary>
      <p className="my-3 text-sm opacity-75">Run the dataset adapter from the project folder. Import its summary to view real-image metrics here.</p>
      <pre className="overflow-x-auto rounded-lg bg-black/5 p-3 text-xs leading-relaxed">{".\\.venv\\Scripts\\python.exe -m backend.experiments.benchmark --dataset coverage --dataset-root datasets\\COVERAGE --out results\\coverage\n.\\.venv\\Scripts\\python.exe -m backend.jobs results\\coverage\\summary.json"}</pre>
      <p className="mt-2 text-xs opacity-75">Supported adapters include COVERAGE, CASIA v2.0 and CoMoFoD. See docs/experiments.md for release layouts.</p></details>
  </div>;
}
