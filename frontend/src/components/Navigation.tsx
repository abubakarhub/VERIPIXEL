import { useEffect, useRef } from "react";
import { BarChart3, Blocks, ChevronRight, Copy, FileChartColumn, Fingerprint, LayoutGrid, ScanLine, ShieldCheck, X } from "lucide-react";
import { routes, type Route } from "../navigation";
import { motion, useReducedMotion } from "framer-motion";

const groups = [
  { title: "Workspace", items: [{id: "overview", icon: LayoutGrid}, {id:"analyze",icon:ScanLine}, {id:"reports",icon:FileChartColumn}] },
  { title: "Laboratory", items: [{id:"copy",icon:Copy}, {id:"forensic",icon:Fingerprint}, {id:"simulator",icon:Blocks}, {id:"benchmark",icon:BarChart3}] },
] as const;

export function Brand() {
  return <div className="vp-brand">
    <span className="vp-mark" aria-hidden="true"><span/><span/><span/><span/><span/><span/></span>
    <div><strong>Veri<span>Pixel</span></strong><small>Forensics studio</small></div>
  </div>;
}

interface Props {current:Route; open:boolean; onClose:()=>void; onRoute:(r:Route)=>void;}
export default function Navigation({current,open,onClose,onRoute}:Props) {
  const reduceMotion=useReducedMotion();
  const close = useRef<HTMLButtonElement>(null);
  const nav = useRef<HTMLElement>(null);
  useEffect(()=>{
    if (!open) return;
    const previous = document.activeElement as HTMLElement | null;
    close.current?.focus();
    const handle = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      if (e.key === "Tab") {
        const items = nav.current?.querySelectorAll<HTMLElement>("button,a");
        if (!items?.length) return;
        if (e.shiftKey && document.activeElement === items[0]) { e.preventDefault(); items[items.length-1].focus(); }
        if (!e.shiftKey && document.activeElement === items[items.length-1]) { e.preventDefault(); items[0].focus(); }
      }
    };
    window.addEventListener("keydown",handle);
    return ()=>{ window.removeEventListener("keydown",handle); previous?.focus(); };
  },[open,onClose]);
  return <>
    {open && <button type="button" className="vp-scrim" aria-label="Dismiss navigation" onClick={onClose}/>}
    <aside ref={nav} className={"vp-sidebar" + (open ? " expanded":"")} aria-label="Workspace sidebar">
      <div className="vp-brand-row"><Brand/><button ref={close} className="vp-sidebar-close vp-icon-button" aria-label="Close navigation" onClick={onClose}><X size={19}/></button></div>
      <nav aria-label="Main navigation">{groups.map(group=><div className="vp-nav-group" key={group.title}>
        <h2>{group.title}</h2>
        {group.items.map(({id,icon:Icon})=><a href={`#${id}`} key={id} aria-current={id===current ? "page":undefined}
          className={"vp-nav-item" + (id===current ? " active":"")} onClick={e=>{if(e.metaKey||e.ctrlKey||e.shiftKey||e.altKey)return;e.preventDefault();onRoute(id);onClose();}}>
          {id===current && <motion.i className="vp-active-mark" layoutId="active-nav-mark" aria-hidden="true"
            transition={{duration:reduceMotion ? 0 : .20,ease:[.22,1,.36,1]}}/>}
          <Icon size={18} strokeWidth={1.7}/><span>{routes[id]}</span>{id===current && <ChevronRight className="vp-nav-current" size={14}/>}
        </a>)}
      </div>)}</nav>
      <footer className="vp-side-foot"><span className="vp-foot-icon"><ShieldCheck size={21}/></span><div><strong>Local workspace</strong><small>On-device processing</small></div></footer>
    </aside>
  </>;
}
