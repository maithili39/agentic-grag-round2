import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import Ask from "./Ask.jsx";
import { DocumentPanel } from "./parts.jsx";
import Results from "./Results.jsx";
import "./styles.css";

const pageFromHash = () => (window.location.hash === "#results" ? "results" : "ask");

function App() {
  const [page, setPage] = useState(pageFromHash);
  const [status, setStatus] = useState(null);
  const [doc, setDoc] = useState(null);

  useEffect(() => {
    const onHash = () => setPage(pageFromHash());
    window.addEventListener("hashchange", onHash);
    fetch("/api/status").then((r) => r.json()).then(setStatus).catch(() => setStatus({ offline: true }));
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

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

function Connection({ status }) {
  if (!status) return <div className="connection">Connecting…</div>;
  if (status.offline) return <div className="connection bad">Not available right now</div>;
  return (
    <div className={`connection${status.tigergraph ? "" : " bad"}`}>
      {status.cloud ? "TigerGraph Cloud" : status.tigergraph ? "TigerGraph connected" : "TigerGraph not available"}
      <span className="model">{status.model}</span>
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
