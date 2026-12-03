import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { api, setCode } from "./api.js";
import Ask from "./Ask.jsx";
import { DocumentPanel } from "./parts.jsx";
import Results from "./Results.jsx";
import "./styles.css";

const pageFromHash = () => (window.location.hash === "#results" ? "results" : "ask");

function App() {
  const [page, setPage] = useState(pageFromHash);
  const [status, setStatus] = useState(null);
  const [doc, setDoc] = useState(null);

  const connect = () => api("/api/status")
    .then(async (r) => setStatus(r.status === 401 ? { locked: true } : await r.json()))
    .catch(() => setStatus({ offline: true }));

  useEffect(() => {
    const onHash = () => setPage(pageFromHash());
    window.addEventListener("hashchange", onHash);
    connect();
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  if (status?.locked) return <Locked onCode={(c) => { setCode(c); connect(); }} />;
  return (
    <>
      <header className="top">
        <div className="brand">Agentic GraphRAG</div>
        <nav aria-label="Pages">
          <a href="#ask" aria-current={page === "ask" ? "page" : undefined}>Ask</a>
          <a href="#results" aria-current={page === "results" ? "page" : undefined}>Results</a>
        </nav>
        <Connection status={status} />
      </header>
      {/* Ask stays mounted, so a running question survives a look at the results. */}
      <main hidden={page !== "ask"}><Ask status={status} onDoc={setDoc} /></main>
      {page === "results" && <main><Results onDoc={setDoc} /></main>}
      {doc && <DocumentPanel id={doc} onClose={() => setDoc(null)} />}
    </>
  );
}

function Locked({ onCode }) {
  const [value, setValue] = useState("");
  return (
    <main>
      <form onSubmit={(e) => { e.preventDefault(); onCode(value); }}>
        <label htmlFor="code">Access code</label>
        <input id="code" className="code" value={value} onChange={(e) => setValue(e.target.value)} autoComplete="off" autoFocus />
        <div className="form-row"><button className="primary" disabled={!value.trim()}>Open</button></div>
      </form>
    </main>
  );
}

function Connection({ status }) {
  if (!status) return <div className="connection">Connecting…</div>;
  if (status.offline) return <div className="connection bad">Not available right now</div>;
  return (
    <div className={`connection${status.tigergraph ? "" : " bad"}`}>
      {status.tigergraph ? "TigerGraph connected" : "TigerGraph not available"}
      <span className="model">{status.model}</span>
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
