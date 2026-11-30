import { useEffect, useState } from "react";
import { ArrowUpRight, Download, FileText, FolderOpen, Search, Trash2 } from "lucide-react";
import "./reports.css";

interface SavedCase {
  id: string;
  filename: string;
  created_at: string;
  score: number | null;
  status: string;
  width: number;
  height: number;
  elapsed_ms: number;
  thumbnail_url: string;
}

interface ReportsProps {
  onOpen: (id: string) => void;
  onDeleted?: (id: string) => void;
}

export default function Reports({ onOpen, onDeleted }: ReportsProps) {
  const [rows, setRows] = useState<SavedCase[]>([]);
  const [loading, setLoading] = useState(true);
  const [revision, setRevision] = useState(0);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("");
  const [confirm, setConfirm] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    const abort = new AbortController();
    setLoading(true);
    setError("");
    fetch("/api/history", { signal: abort.signal })
      .then(async (r) => {
        if (!r.ok) throw new Error("Could not load the case archive.");
        return (await r.json()) as SavedCase[];
      })
      .then(setRows)
      .catch((e: Error) => { if (!abort.signal.aborted) setError(e.message); })
      .finally(() => { if (!abort.signal.aborted) setLoading(false); });
    return () => abort.abort();
  }, [revision]);

  async function remove(id: string) {
    setDeleting(true);
    setError("");
    try {
      const response = await fetch(`/api/analysis/${id}`, { method: "DELETE" });
      if (!response.ok && response.status !== 404) throw new Error("Could not delete this case. Please try again.");
      setRows((previous) => previous.filter((item) => item.id !== id));
      setConfirm(null);
      onDeleted?.(id);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Deletion failed.");
    } finally {
      setDeleting(false);
    }
  }

  const query = filter.trim().toLowerCase();
  const visible = rows.filter((row) => [row.filename, row.id, row.status].some((s) => s.toLowerCase().includes(query)));
  return (
    <section className="report-page" aria-label="Reports">
      <header className="report-intro">
        <div><h1>Reports</h1><p>Review saved analyses and download their evidence reports.</p></div>
        <FileText size={34} strokeWidth={1.35} aria-hidden="true" />
      </header>
      <section className="report-library">
        <header className="report-tools">
          <h2>Case archive <span>{rows.length}</span></h2>
          {rows.length > 0 && <label className="report-search"><Search size={16} aria-hidden="true" />
            <input type="search" aria-label="Search case archive" placeholder="Search cases" value={filter}
              onChange={(e) => setFilter(e.target.value)} /></label>}
        </header>
        {error && <div className="report-error" role="alert">{error} <button onClick={() => setRevision((n) => n + 1)}>Reload</button></div>}
        {loading && <p className="report-empty" role="status">Loading the local archive…</p>}
        {!loading && !error && rows.length === 0 && <div className="report-empty"><FolderOpen size={34} strokeWidth={1.4} />
          <h3>No saved cases yet</h3><p>Analyze an image to create the first report.</p></div>}
        {!loading && rows.length > 0 && visible.length === 0 && <p className="report-empty">No cases match “{filter}”.</p>}
        {!loading && visible.map((row) => <article key={row.id} className="report-row">
          <img src={row.thumbnail_url} alt="" loading="lazy" className="report-thumb" />
          <div className="report-case"><button className="report-name" onClick={() => onOpen(row.id)}>
            {row.filename}<ArrowUpRight size={14} /></button>
            <div>{row.width} × {row.height}<i>·</i>{new Date(row.created_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}</div>
            <small>CASE {row.id.slice(0, 8).toUpperCase()}</small>
          </div>
          <span className={`report-band band-${row.status}`}>{row.status} {row.score === null ? "" : `· ${(row.score * 100).toFixed(1)}/100`}</span>
          <div className="report-actions">
            <a href={`/api/report/${row.id}`} download><Download size={15} /> PDF</a>
            <button aria-label={`Delete ${row.filename}`} title="Delete case" disabled={deleting} onClick={() => setConfirm(row.id)}><Trash2 size={15} /></button>
          </div>
          {confirm === row.id && <div className="report-confirm" role="group" aria-label="Confirm case deletion">
            <span>Delete this case, its original image, and all saved maps?</span>
            <button disabled={deleting} onClick={() => setConfirm(null)}>Keep case</button>
            <button className="report-remove" disabled={deleting} onClick={() => void remove(row.id)}>{deleting ? "Deleting…" : "Delete case"}</button>
          </div>}
        </article>)}
      </section>
    </section>
  );
}
