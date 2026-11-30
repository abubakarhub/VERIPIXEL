const strengthLayers = new Set(["fusion", "fusion_raw", "local_edits", "noise", "dct"]);

const layerKeys: Record<string, {label: string; color: string}[]> = {
  ground_truth: [{label:"Marked region",color:"#fff"}, {label:"Outside mask",color:"#000"}],
  ela: [{label:"Smaller difference",color:"#000"}, {label:"Larger difference",color:"#fff"}],
  sift: [{label:"Matched area",color:"#f7523d"}],
  orb: [{label:"Matched area",color:"#f7523d"}],
  sift_lines: [{label:"Matched points",color:"#26e9ca"}, {label:"Connection",color:"#fbb845"}],
  orb_lines: [{label:"Matched points",color:"#26e9ca"}, {label:"Connection",color:"#fbb845"}],
};

const opacityExamples = [
  {value:0, label:"Hidden"},
  {value:50, label:"Half strength"},
  {value:100, label:"Full layer"},
];

interface Props {
  layer: string;
  title: string;
  photo: string;
  opacity: number;
  filtered?: boolean;
  onOpacity: (value: number) => void;
}

export default function OverlayGuide({layer,title,photo,opacity,onOpacity,filtered}: Props) {
  const strength = strengthLayers.has(layer);
  return <aside className="an-overlay-guide" aria-label="Overlay guide">
    <div>
      <h3>{title} colors</h3>
      {strength ? <>
        <div className={filtered ? "an-color-ramp filtered" : "an-color-ramp"} aria-hidden="true"/>
        <div className="an-ramp-labels"><span>{filtered ? "Clear · Below threshold" : "Teal · Weaker"}</span><span>Gold · Stronger</span><span>Red · Strongest</span></div>
        <p>{filtered ? "Clear pixels have no retained highlight. Select Unfiltered evidence to inspect weaker signals." : "These colors show local evidence strength. Natural edges and textures can also light up."}</p>
      </> : <div className="an-layer-key">
        {layerKeys[layer]?.map(({label,color})=><span key={label}>
          <i style={{backgroundColor:color}} aria-hidden="true"/>{label}
        </span>)}
      </div>}
      {layer==="fusion" && !filtered && <p>Matching detail can highlight both copies. The map shows where they match.</p>}
    </div>
    <div>
      <h3>What opacity changes</h3>
      <div className="an-opacity-examples" role="group" aria-label="Overlay opacity presets">
        {opacityExamples.map(({value,label})=><button type="button" key={value} aria-pressed={value===opacity}
          onClick={()=>onOpacity(value)} aria-label={`Set overlay opacity to ${value}%`}>
          <span className="an-opacity-preview" aria-hidden="true">
            <img src={photo} alt="" /><i style={{opacity:value/100}} />
          </span>
          <strong>{value}%</strong><span>{label}</span>
        </button>)}
      </div>
      <p>The slider changes visibility. At 100%, weak areas can still look faint. Detector scores stay the same.</p>
    </div>
  </aside>;
}
