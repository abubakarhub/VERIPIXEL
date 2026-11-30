import type { CopyRegions } from "../types";

interface Props {
  original: string;
  edited: string;
  heatmap: string;
  width: number;
  height: number;
  regions: CopyRegions;
}

export default function CopyComparison({original,edited,heatmap,width,height,regions}: Props) {
  const photos = [
    {url:original, marker:"source", box:regions.source, heading:"Before", label:"Original rocket", alt:"Unedited photograph with one rocket"},
    {url:edited, marker:"destination", box:regions.destination, heading:"After", label:"Pasted rocket", alt:"Edited photograph with a second rocket on the right"},
    {url:edited, marker:"heatmap", box:regions.destination, heading:"Detector heatmap", label:"Known paste area", alt:"Edited photograph beneath the combined evidence overlay"},
  ];

  return <section className="an-panel an-copy-comparison" aria-label="Copy before and after">
    <h2>Before, after, and detector heatmap</h2>
    <div className="an-copy-grid">
      {photos.map(({url,marker,box,heading,label,alt})=>{
        const [x,y,w,h]=box;
        return <figure key={marker} className={`an-copy-${marker}`}>
          <figcaption><strong>{heading}</strong><span><i aria-hidden="true"/>{label}</span></figcaption>
          <div className="an-copy-photo">
            <img src={url} alt={alt} width={width} height={height}/>
            {marker==="heatmap" && <img className="an-copy-overlay" src={heatmap} alt="Combined detector evidence" width={width} height={height}/>}
            <span className="an-copy-marker" aria-hidden="true"
              style={{left:`${100*x/width}%`,top:`${100*y/height}%`,width:`${100*w/width}%`,height:`${100*h/height}%`}}/>
          </div>
        </figure>;
      })}
    </div>
    <p>The dashed outline marks the known paste area. Color inside it shows where the detector found evidence.</p>
  </section>;
}
