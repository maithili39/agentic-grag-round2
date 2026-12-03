import React, { useEffect, useRef, useState } from "react";
import { api } from "./api.js";

export const STATUS = {
  answered: "Answered",
  partial: "Partly answered",
  not_in_corpus: "Not in the corpus",
};

export const StatusBadge = ({ status }) => <span className={`badge ${status}`}>{STATUS[status] || status}</span>;

const DOC_ID = /(SYN-LA28-S?\d+|Q\d{4,})/;

/** Text with its document ids as buttons that open the document. */
export function Linked({ text, onDoc }) {
  return String(text).split(DOC_ID).map((part, i) =>
    i % 2 ? <button key={i} className="doclink" onClick={() => onDoc(part)}>{part}</button> : part);
}

export function AnswerText({ answer, onDoc }) {
  const text = typeof answer === "string" ? answer : JSON.stringify(answer, null, 2);
  const [main, others] = text.split("\nOther sources: ");
  return (
    <>
      <div className="answer-text"><Linked text={main} onDoc={onDoc} /></div>
      {others && (
        <div className="others">
          <h4>Other sources, and why they differ</h4>
          <ul>{others.split("; [").map((o, i) => <li key={i}><Linked text={i ? `[${o}` : o} onDoc={onDoc} /></li>)}</ul>
        </div>
      )}
    </>
  );
}

export function Answer({ record, onDoc, prices }) {
  const cost = prices && (record.input_tokens * prices.price_in + record.output_tokens * prices.price_out) / 1e6;
  return (
    <section className="answer" aria-live="polite">
      <StatusBadge status={record.status} />
      {record.status !== "not_in_corpus" && <AnswerText answer={record.answer} onDoc={onDoc} />}
      <p className="explanation"><Linked text={record.explanation} onDoc={onDoc} /></p>
      {record.citations.length > 0 && (
        <div className="citations">
          <span>Sources</span>
          {record.citations.map((c) => <button key={c} className="chip" onClick={() => onDoc(c)}>{c}</button>)}
        </div>
      )}
      <dl className="facts">
        <div><dt>Time</dt><dd>{(record.latency_ms / 1000).toFixed(1)} s</dd></div>
        <div><dt>Tokens</dt><dd>{(record.input_tokens + record.output_tokens).toLocaleString()}</dd></div>
        {cost > 0 && <div><dt>Cost</dt><dd>${cost.toFixed(3)}</dd></div>}
      </dl>
    </section>
  );
}

const NAMES = {
  plan: "Plan the search", llm_review: "Read the results", llm_answer: "Write the answer",
  status_check: "Check what the answer gives", answer_check: "Check the sources",
  embed_query: "Prepare the meaning search", repeat_call: "Reuse an earlier result",
};
const VERDICTS = { value: "gives what was asked", yes_no: "gives a definite yes or no", part: "gives part of it", none: "establishes nothing" };

function detail(step) {
  if (step.tigergraph) {
    return Object.entries(step.params || {})
      .filter(([k, v]) => v !== "" && v !== 0 && v !== 9999 && v !== false && !(Array.isArray(v) && !v.length) && !["lim", "k", "min_hits", "max_chunks"].includes(k))
      .map(([k, v]) => `${k.replaceAll("_", " ")}: ${Array.isArray(v) ? v.join(" ") : v}`).join(", ");
  }
  if (step.requested) return `Asks for ${step.requested.map((r) => r.tool.replaceAll("_", " ")).join(", ")}`;
  if (step.verdict) return `The draft ${VERDICTS[step.verdict] || step.verdict}`;
  return step.note || (step.notes || []).join("; ");
}

/** What the agent did, in order. */
export function Trace({ steps }) {
  return (
    <ol className="trace">
      {steps.map((s) => {
        const kind = s.tigergraph ? "graph" : "input_tokens" in s ? "model" : "local";
        return (
          <li key={s.step} className={kind}>
            <div className="step-head">
              <span className="step-name">{s.tigergraph ? <code>{s.query}</code> : NAMES[s.tool] || s.tool}</span>
              <span className="step-fact">
                {s.tigergraph ? `${s.rows} row${s.rows === 1 ? "" : "s"}` : kind === "model" ? `${(s.input_tokens + s.output_tokens).toLocaleString()} tokens` : ""}
                {s.ms >= 1 && <> · {s.ms >= 1000 ? `${(s.ms / 1000).toFixed(1)} s` : `${Math.round(s.ms)} ms`}</>}
              </span>
            </div>
            <div className="step-detail">{detail(s)}</div>
          </li>
        );
      })}
    </ol>
  );
}

export const TraceLegend = () => (
  <div className="legend"><span className="key">Gemini</span><span className="key graph">TigerGraph</span></div>
);

export function DocumentPanel({ id, onClose }) {
  const [doc, setDoc] = useState(null);
  const ref = useRef(null);
  useEffect(() => {
    setDoc(null);
    api(`/api/doc?id=${encodeURIComponent(id)}`).then((r) => r.json()).then(setDoc)
      .catch(() => setDoc({ error: "The document couldn't be loaded. Try again." }));
  }, [id]);
  useEffect(() => {
    if (!ref.current.open) ref.current.showModal();
  }, []);
  return (
    <dialog ref={ref} className="document" onClose={onClose} onClick={(e) => e.target === ref.current && ref.current.close()}>
      <div className="document-body">
        <div className="document-head">
          <div><h2>{doc?.title || id}</h2><code>{id}</code></div>
          <button onClick={() => ref.current.close()}>Close</button>
        </div>
        {!doc ? <p>Loading…</p> : doc.error ? <p>{doc.error}</p> : <div className="document-text">{doc.text}</div>}
      </div>
    </dialog>
  );
}
