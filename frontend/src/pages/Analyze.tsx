import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { AlertCircle, ArrowRight, Camera, Check, ChevronDown, Clock3, Download, FileImage, FolderOpen, ImagePlus, Layers, LoaderCircle, Maximize, ScanLine, SlidersHorizontal, UploadCloud, X, ZoomIn } from "lucide-react";
import { getJson, parseJson } from "../api";
import OverlayGuide from "../components/OverlayGuide";
import CopyComparison from "../components/CopyComparison";
import type { Analysis, CopyRegions, Sample } from "../types";
import "./analyze.css";

interface Props {
  analysis: Analysis | null;
  samples: Sample[];
  selectedSample?: Sample | null;
  startNew?: number;
  onAnalyzed: (analysis: Analysis) => void;
  onInspect: (route: "copy" | "forensic") => void;
}

const methods: Record<string, string> = {
  fusion: "Combined evidence", fusion_raw: "Unfiltered evidence", sift: "SIFT regions", orb: "ORB regions", ela: "ELA residual",
  local_edits: "Splice and exposure evidence",
  noise: "Local noise", dct: "DCT variation", sift_lines: "SIFT keypoint matches", orb_lines: "ORB keypoint matches",
  ground_truth: "Known edit mask",
};
const editLabels = { "copy-move": "Copy-move", splice: "Splice", brightness: "Brightness edit" };
const score = (value: number | null) => value === null ? "—" : (100 * value).toFixed(1);

function ScoreBreakdown({item}: {item: Analysis}) {
  const available = (name: string) => {
    const detector = item.detectors[name];
    return detector?.applicable ? detector.score : null;
  };
  const copyScores = [available("sift"), available("orb")].filter((value): value is number => value != null);
  const signals = [
    {key: "copy_move", label: "Copy-move (stronger of SIFT and ORB)", value: copyScores.length ? Math.max(...copyScores) : null},
    {key: "ela", label: "JPEG recompression (ELA)", value: available("ela")},
    {key: "noise", label: "Local noise", value: available("noise")},
    {key: "dct", label: "Block frequencies (DCT)", value: available("dct")},
  ];
  return <details className="an-score-details">
    <summary>How the edit evidence score is calculated <ChevronDown size={15}/></summary>
    <p>VeriPixel multiplies each signal score by its weight and adds the points. Stronger signals add more points. When a signal is unavailable, the remaining weights are scaled to add up to 100%.</p>
    <table aria-label="Edit evidence score breakdown">
      <thead><tr><th scope="col">Signal</th><th scope="col">Score</th><th scope="col">Weight</th><th scope="col">Points</th></tr></thead>
      <tbody>{signals.map(({key,label,value})=>{
        const weight = item.fusion.weights[key] ?? 0;
        return <tr key={key}><th scope="row">{label}</th><td>{score(value)}</td>
          <td>{(weight*100).toFixed(1)}%</td><td>{value == null ? "—" : score(value*weight)}</td></tr>;
      })}</tbody>
      <tfoot><tr><th scope="row" colSpan={3}>Total out of 100</th><td>{score(item.fusion.score)}</td></tr></tfoot>
    </table>
    <p>Below 40 is low, 40 to under 70 is moderate, and 70 or above is high. If the available signals cover less than 60% of the configured weight, the result is inconclusive. Table values are rounded.</p>
  </details>;
}

function Evidence({item, copyRegions, onNew, onInspect}: {
  item: Analysis;
  copyRegions?: CopyRegions;
  onNew: () => void;
  onInspect: Props["onInspect"];
}) {
  const [layer, setLayer] = useState("fusion");
  const [opacity, setOpacity] = useState(85);
  const split = useRef(item.fusion.highlight_model ? 0 : 44);
  const splitInput = useRef<HTMLInputElement>(null);
  const overlay = useRef<HTMLImageElement>(null);
  const divider = useRef<HTMLDivElement>(null);
  const splitFrame = useRef<number | null>(null);
  const [zoom, setZoom] = useState(100);
  const stage = useRef<HTMLDivElement>(null);
  const evidence = item.known_edit ? {...item.maps, ground_truth: item.known_edit.mask_url} : item.maps;
  const available = Object.keys(methods).filter((name) => evidence[name]);
  const origin = item.ai_origin;
  const [training, setTraining] = useState(item.ai_training);
  const [savingLabel, setSavingLabel] = useState(false);
  const [labelError, setLabelError] = useState("");
  const verified = origin?.status === "verified_ai";
  const proof = origin?.proof;
  const noMarks = layer === "fusion" && item.fusion.highlight_pixels === 0;
  const learnedLabel = training?.label ?? training?.match;
  const adjusted = training?.adjusted;
  const displayScore = adjusted?.score ?? origin?.score;

  async function saveLabel(label: "ai" | "real" | "clear") {
    setSavingLabel(true);
    setLabelError("");
    try {
      const form = new FormData();
      form.set("label", label);
      const response = await fetch(`/api/analysis/${item.id}/ai-training`, {method: "POST", body: form});
      setTraining(await parseJson<NonNullable<Analysis["ai_training"]>>(response));
    } catch (error) {
      setLabelError(error instanceof Error ? error.message : "Could not save the training label.");
    } finally {
      setSavingLabel(false);
    }
  }

  function paintSplit() {
    if (overlay.current) overlay.current.style.clipPath = `inset(0 0 0 ${split.current}%)`;
    if (divider.current) divider.current.style.transform = `translateX(${split.current}cqw) translateX(-50%)`;
  }

  function moveSplit(value: number) {
    split.current = value;
    if (splitFrame.current !== null) return;
    splitFrame.current = requestAnimationFrame(() => {
      splitFrame.current = null;
      paintSplit();
    });
  }

  function setSplit(value: number) {
    if (splitInput.current) splitInput.current.valueAsNumber = value;
    moveSplit(value);
  }

  useLayoutEffect(() => {
    paintSplit();
    return () => {
      if (splitFrame.current !== null) cancelAnimationFrame(splitFrame.current);
      splitFrame.current = null;
    };
  }, [noMarks]);

  return <div className="an-page">
    <header className="an-heading"><div><p className="an-kicker">IMAGE ANALYSIS</p><h1>{item.filename}</h1>
      <p>{item.image_format} <b>·</b> {item.width} × {item.height} pixels <b>·</b> {(item.elapsed_ms/1000).toFixed(2)} s</p></div>
      <button className="an-btn" onClick={onNew}><ImagePlus size={16}/> New image</button></header>
    <section className="an-panel an-assessment" aria-label="AI image check">
      <div>
        <h2>{verified ? "AI-generated · Verified" :
          learnedLabel ? `${learnedLabel === "ai" ? "AI-generated" : "Real photo"} · ${training?.label ? "Your label" : "Matches labeled example"}` :
          origin?.status === "likely_ai" ? "Likely AI-generated" :
          origin?.status === "inconclusive" ? "Inconclusive" : "AI check unavailable"}</h2></div>
      <div><p>{item.ai_origin?.message ?? "Run a new analysis to check this image for AI generation."}</p>
        {displayScore != null && <div className="an-ai-result-score" aria-live="polite" aria-atomic="true">
          <span>{adjusted ? "AI score with label" : "Model score"} <strong className="an-ai-score">{(displayScore * 100).toFixed(1)} out of 100</strong>
            {!adjusted && origin && <> · {origin.model}</>}</span>
          {adjusted && origin?.score != null && <p>
            Original model score {score(origin.score)} out of 100. Your AI label added {score(adjusted.score-origin.score)} points
            with supporting pixel evidence of {score(adjusted.evidence)} out of 100 from {adjusted.model}.
          </p>}
        </div>}
        {displayScore != null && <details className="an-score-details">
          <summary>What the AI score means <ChevronDown size={15}/></summary>
          <p>The model looks at patterns across the whole image and maps its output to a 0–100 scale. Higher scores mean stronger AI-like patterns. Lower scores mean the model saw weaker signs. An image can still be AI-generated with a low score.</p>
          <p>An AI label can raise the displayed score when the supporting pixel score reaches 50 out of 100. The increase is larger when the supporting evidence is stronger and the original score has more room to rise.</p>
        </details>}
        {origin?.status === "inconclusive" && <p>{learnedLabel
          ? "The pixel check alone was inconclusive. The result above uses the local training label."
          : "Inconclusive means VeriPixel is unsure whether AI made this image."}</p>}
        {proof && <dl className="an-origin-proof" aria-label="Signed AI creation record">
          <div><dt>Signed by</dt><dd>{proof.signer ?? "Trusted credential"}</dd></div>
          {proof.tool && <div><dt>Creation tool</dt><dd>{proof.tool}</dd></div>}
          <div><dt>What the record says</dt><dd>Created by AI</dd></div>
          <div><dt>File check</dt><dd>Signature is trusted and matches this upload</dd></div>
        </dl>}
        {verified && !proof && <p>Run a new analysis to see the signer and creation details.</p>}
        {training && <div className="an-training" aria-label="Local AI training">
          <p role="status">{savingLabel ? "Saving label and checking the score…" : training.label
            ? `Used for local training as ${training.label === "ai" ? "AI-generated" : "a real photo"}.`
            : training.match
              ? `Matches a local example labeled ${training.match === "ai" ? "AI-generated" : "real photo"}.`
              : "Waiting for a label. If you know how this image was made, label it so VeriPixel can recognize future copies."}</p>
          {!savingLabel && learnedLabel === "ai" && !verified && !adjusted && <p>The model score stays the same when there is too little AI-like evidence for an increase.</p>}
          <div className="an-training-actions">
            <button className="an-btn" type="button" aria-pressed={training.label === "ai"} disabled={savingLabel} onClick={()=>void saveLabel("ai")}>Label AI-generated</button>
            {!verified && <button className="an-btn" type="button" aria-pressed={training.label === "real"} disabled={savingLabel} onClick={()=>void saveLabel("real")}>Label real photo</button>}
            {training.label && <button className="an-btn" type="button" disabled={savingLabel} onClick={()=>void saveLabel("clear")}>Remove label</button>}
          </div>
          {labelError && <p role="alert">{labelError}</p>}
        </div>}
      </div>
    </section>
    {item.known_edit && <section className="an-panel an-edit-reference" aria-label="Known sample edit">
      <div><h2>Confirmed edit · {editLabels[item.known_edit.kind]}</h2>
        <p>{item.known_edit.description} The evidence score comes from the detectors.</p>
        <p>The mask marks {item.known_edit.kind === "copy-move" ? "the copied region and its duplicate" : "the edited region"} in white.</p></div>
      <div><button className="an-btn" onClick={()=>{setLayer("ground_truth");setSplit(50);setOpacity(100);}}>Show known edit mask</button>
        <a href={item.known_edit.original_url} className="an-btn" download>Download unedited original</a></div>
    </section>}
    {item.known_edit && copyRegions && <CopyComparison original={item.known_edit.original_url}
      edited={item.preview_url} heatmap={item.maps.fusion} width={item.width} height={item.height} regions={copyRegions}/>}
    <section className="an-panel" aria-label="Image comparison">
      <header className="an-panel-head"><h2><Layers size={17}/> Image comparison</h2>
        <label className="an-select"><span className="sr-only">Evidence layer</span>
          <select value={layer} onChange={(e) => setLayer(e.target.value)}>
            {available.map((m) => <option key={m} value={m}>{methods[m]}</option>)}</select></label></header>
      {noMarks && <div className="an-empty-overlay" role="status">
        <strong>No colored marks in this view</strong>
        <p>VeriPixel found no specific spot with enough evidence of copying, pasting, or a local brightness change to mark it.
          {verified && " The signed record tells us how the whole image was made. The colors show possible changes in specific spots."}</p>
      </div>}
      <div className="an-stage" ref={stage} role="group" aria-label="Original and evidence comparison">
        <div className="an-image-scroll">
          <div className="an-frame" style={{width:`${zoom}%`,maxWidth:zoom === 100 ? `min(100%, ${460*item.width/item.height}px)` : undefined,aspectRatio:`${item.width} / ${item.height}`}}>
            <img src={item.preview_url} alt="Uploaded image" />
            {!noMarks && <>
              <img ref={overlay} className="an-layer" src={evidence[layer]} alt={methods[layer]} style={{opacity: opacity / 100}}/>
              <div ref={divider} className="an-divider" aria-hidden="true"><span>‹ ›</span></div>
              <input ref={splitInput} className="an-split" type="range" min="0" max="100" step="0.1"
                defaultValue={split.current} onInput={e => moveSplit(e.currentTarget.valueAsNumber)}
                onKeyDown={e => {
                  const direction = e.key === "ArrowRight" || e.key === "ArrowUp" ? 1 :
                    e.key === "ArrowLeft" || e.key === "ArrowDown" ? -1 : 0;
                  if (!direction) return;
                  e.preventDefault();
                  setSplit(Math.min(100, Math.max(0, split.current + direction)));
                }} aria-label="Original and evidence split position"/>
            </>}
          </div>
        </div>
        <span className="an-tag left">{item.known_edit ? "Sample image" : "Uploaded image"}</span>{!noMarks && <span className="an-tag right">{methods[layer]}</span>}
      </div>
      <div className="an-controls">{!noMarks && <label>Overlay opacity <input type="range" value={opacity} min="0" max="100" onChange={(e) => setOpacity(+e.target.value)}/> {opacity}%</label>}
        <label><ZoomIn size={15}/> <select aria-label="Image zoom" value={zoom} onChange={e=>setZoom(+e.target.value)}>
          {[100,150,200].map(z=><option key={z} value={z}>{z}%</option>)}</select></label>
        {document.fullscreenEnabled && <button className="an-icon" aria-label="View image fullscreen" title="View image fullscreen" onClick={() => {void stage.current?.requestFullscreen().catch(()=>undefined);}}><Maximize size={16}/></button>}</div>
      {layer==="fusion" && item.fusion.highlight_model && !noMarks && <p className="an-highlight-status" role="status">
        Highlighted regions met the trained threshold. Matching copies can both light up. Select an evidence layer to inspect the signal.
      </p>}
      {!noMarks && <OverlayGuide layer={layer} title={methods[layer]} photo={item.preview_url} opacity={opacity} onOpacity={setOpacity}
        filtered={Boolean(item.fusion.highlight_model) && (layer==="fusion" || layer==="local_edits")}/>}
    </section>
    <section className="an-panel an-assessment">
      <div><p className="an-kicker">FUSED EVIDENCE</p><div className="an-score">{score(item.fusion.score)} <small>/ 100</small></div>
        <span className={`an-status is-${item.fusion.status}`}>{item.fusion.status} evidence</span></div>
      <div><h2>Evidence assessment</h2><p>{item.fusion.explanation}</p><small>Available fusion weight · {(item.fusion.coverage*100).toFixed(0)}%</small>
        <ScoreBreakdown item={item}/>
        {item.trained_fusion && <p>{item.trained_fusion.description} ({item.trained_fusion.algorithm}) · {score(item.trained_fusion.score)}/100. Training set · {item.trained_fusion.training_dataset}.</p>}</div>
    </section>
    <div className="an-results-head"><h2>Detector findings</h2><a className="an-btn" href={`/api/report/${item.id}`} download><Download size={15}/> Export PDF</a></div>
    <div className="an-method-grid">{["sift","orb","ela","noise","dct"].map((key) => {
      const det = item.detectors[key];
      return <article className="an-panel an-method" key={key}><div><span className="an-kicker">{key.toUpperCase()}</span><strong>{score(det.score)}<small> / 100</small></strong></div>
        <p>{det.explanation}</p><footer><span>{det.applicable ? "Applicable" : "Insufficient evidence"} · {det.elapsed_ms.toFixed(0)} ms</span>
          <button onClick={() => onInspect(key === "sift" || key === "orb" ? "copy" : "forensic")} aria-label={`Inspect ${key} details`}><ArrowRight size={16}/></button></footer></article>;
    })}</div>
    <details className="an-panel an-details"><summary>Case provenance <ChevronDown size={15}/></summary>
      <p>Case {item.id} · {new Date(item.created_at).toLocaleString()}</p><p>Original SHA-256 <code>{item.sha256}</code></p>
      <a href={item.original_url} download={item.filename} className="an-btn"><Download size={15}/> Download original bytes</a></details>
  </div>;
}

async function prepareCameraPhoto(file: File): Promise<File> {
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const { naturalWidth: width, naturalHeight: height } = image;
    const [maxWidth, maxHeight] = width >= height ? [1600, 1200] : [1200, 1600];
    const scale = Math.min(1, maxWidth / width, maxHeight / height);
    if (scale === 1 && (file.type === "image/jpeg" || file.type === "image/png")) return file;

    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(width * scale));
    canvas.height = Math.max(1, Math.round(height * scale));
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Could not prepare the camera photo.");
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
    const jpeg = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, "image/jpeg", 0.92));
    if (!jpeg) throw new Error("Could not encode the camera photo.");
    return new File([jpeg], `camera-${canvas.width}x${canvas.height}.jpg`, {type: "image/jpeg"});
  } finally {
    URL.revokeObjectURL(url);
  }
}

export default function Analyze({analysis,samples,selectedSample,startNew,onAnalyzed,onInspect}:Props) {
  const [choosing, setChoosing] = useState(!analysis || !!selectedSample);
  const [source, setSource] = useState<File | Sample | null>(selectedSample ?? null);
  const [preview, setPreview] = useState("");
  const [quality, setQuality] = useState(90);
  const [block, setBlock] = useState(32);
  const [pending, setPending] = useState("");
  const [error, setError] = useState("");
  const [drag, setDrag] = useState(false);
  const [limits, setLimits] = useState<{max_bytes:number;max_pixels:number;max_side:number} | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const cameraInput = useRef<HTMLInputElement>(null);
  const previousNew = useRef(startNew);
  useEffect(() => {
    if (analysis && !selectedSample) setChoosing(false);
  }, [analysis?.id, selectedSample]);
  useEffect(() => {
    if (selectedSample) {setChoosing(true);setSource(selectedSample);setError("");}
  }, [selectedSample]);
  useEffect(() => {
    if (startNew !== previousNew.current) {setChoosing(true);setSource(null);setError("");previousNew.current=startNew;}
  }, [startNew]);
  useEffect(() => {
    const abort = new AbortController();
    getJson<{limits:typeof limits}>("/api/health",abort.signal).then(h=>setLimits(h.limits)).catch(()=>{});
    return () => abort.abort();
  }, []);
  useEffect(() => {
    if (source instanceof File) {
      const url = URL.createObjectURL(source);setPreview(url);return () => URL.revokeObjectURL(url);
    }
    setPreview(source?.url || "");
  }, [source]);
  function chooseFile(file?:File) {
    if (!file) return;
    if (limits && file.size > limits.max_bytes) {setError("This file exceeds the upload size limit.");return;}
    setError("");setSource(file);setChoosing(true);
  }
  async function chooseCameraPhoto(file?: File) {
    if (!file || pending) return;
    setError("");
    setPending("Preparing camera photo…");
    try {
      chooseFile(await prepareCameraPhoto(file));
    } catch {
      setError("Could not open the camera photo. Try capturing it again or upload a JPEG or PNG.");
    } finally {
      setPending("");
    }
  }
  async function analyze() {
    if (!source || pending) return;
    setError("");setPending("Preparing image…");
    try {
      let file: File;
      if (source instanceof File) { file = source; }
      else {
        const r = await fetch(source.url);
        if (!r.ok) throw new Error("Could not read the selected sample.");
        const blob = await r.blob();
        file = new File([blob],source.filename,{type:blob.type});
      }
      const body = new FormData(); body.set("file",file);body.set("quality",String(quality));body.set("block_size",String(block));
      if (!(source instanceof File) && source.known_edit) body.set("sample_id",source.id);
      setPending("Running forensic analysis…");
      const result = await parseJson<Analysis>(await fetch("/api/analyze",{method:"POST",body}));
      setChoosing(false);setSource(null);onAnalyzed(result);
    } catch(e) {setError(e instanceof Error ? e.message : "Analysis failed.");}
    finally {setPending("");}
  }
  if (analysis && !choosing) {
    const knownEdit = analysis.known_edit;
    const copyRegions = knownEdit?.kind === "copy-move"
      ? knownEdit.copy_regions ?? samples.find(s=>s.known_edit?.mask_url === knownEdit.mask_url)?.known_edit?.copy_regions
      : undefined;
    return <Evidence key={analysis.id} item={analysis} copyRegions={copyRegions} onInspect={onInspect}
      onNew={()=>{setChoosing(true);setSource(null);setError("");}}/>;
  }
  const srcName = source instanceof File ? source.name : source?.name;
  return <div className="an-page"><header className="an-heading"><div><h1>Analyze image</h1>
    <p>Examine a photograph for copy-move and compression inconsistencies.</p></div></header>
    <div className="an-upload-grid"><section className="an-panel an-input-panel">
      <header className="an-panel-head"><h2><FileImage size={18}/> Source image</h2><span>JPEG / PNG</span></header>
      <input ref={input} type="file" accept="image/jpeg,image/png" aria-label="Choose image file" className="sr-only"
        onChange={e=>{chooseFile(e.target.files?.[0]);e.target.value="";}}/>
      <input ref={cameraInput} type="file" accept="image/*" capture="environment" hidden
        onChange={e=>{void chooseCameraPhoto(e.target.files?.[0]);e.target.value="";}}/>
      {source ? <div className="an-chosen"><div className="an-selected-photo"><img src={preview} alt={srcName || "Selected image"} /></div>
        <div><span><FileImage size={15}/> {srcName}</span><button className="an-icon" aria-label="Remove selected image" title="Remove selected image" disabled={!!pending} onClick={()=>setSource(null)}><X size={15}/></button></div></div>
        : <button disabled={!!pending} className={`an-drop ${drag ? "dragging":""}`} onClick={()=>input.current?.click()}
          onDragOver={e=>{e.preventDefault();setDrag(true);}} onDragLeave={()=>setDrag(false)}
          onDrop={e=>{e.preventDefault();setDrag(false);chooseFile(e.dataTransfer.files[0]);}}>
          <span className="an-drop-icon"><UploadCloud size={29} strokeWidth={1.5}/></span><strong>Drop an image here</strong>
          <span>or browse files on your device</span>{limits && <small>Up to {Math.floor(limits.max_bytes/1048576)} MiB · {limits.max_pixels/1000000} megapixels</small>}</button>}
      <div className="an-camera-action">
        <button type="button" className="an-btn" disabled={!!pending} onClick={()=>cameraInput.current?.click()}>
          <Camera size={16}/> Take photo
        </button>
        <p>Camera photos fit within 1600 × 1200 px or 1200 × 1600 px in portrait. Resized captures are saved as JPEG.</p>
      </div>
      <details className="an-settings"><summary><SlidersHorizontal size={16}/> Detector settings <ChevronDown size={15}/></summary>
        <label>JPEG recompression quality <input type="number" min="1" max="100" value={quality} onChange={e=>setQuality(e.target.valueAsNumber)}/></label>
        <label>Noise block size <select value={block} onChange={e=>setBlock(+e.target.value)}>{[8,16,32,64,128].map(v=><option key={v}>{v}</option>)}</select></label>
      </details>
      {error && <p className="an-error" role="alert"><AlertCircle size={16}/>{error}</p>}
      <footer className="an-run"><span><Clock3 size={14}/> Local processing</span><button className="an-btn primary" disabled={!source || !!pending || !Number.isInteger(quality) || quality<1 || quality>100} onClick={()=>void analyze()}>
        {pending ? <LoaderCircle size={16} className="animate-spin"/> : <ScanLine size={16}/>} {pending || "Run analysis"}</button></footer>
    </section><section className="an-panel an-samples"><header className="an-panel-head"><h2><FolderOpen size={17}/> Sample collection</h2></header>
      {samples.map(s=><button key={s.id} disabled={!!pending} onClick={()=>{setSource(s);setError("");}} aria-pressed={!(source instanceof File) && source?.id===s.id}>
        <img src={s.url} alt=""/><span><strong>{s.name}</strong><small>{s.known_edit ? `Confirmed edit · ${editLabels[s.known_edit.kind]}` : `Clean control · ${s.width} × ${s.height}`}</small></span>{!(source instanceof File)&&source?.id===s.id ? <Check size={16}/> : <ArrowRight size={15}/>}</button>)}
      {samples.length===0 && <p className="an-sample-note">No local samples are available.</p>}</section></div>
  </div>;
}
