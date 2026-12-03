import React, { useEffect, useRef, useState } from "react";
import { api } from "./api.js";
import { Answer, AnswerText, Trace, TraceLegend } from "./parts.jsx";

const EXAMPLES = [
  "When did the LA 2028 men's triathlon final start, and why do some sources give another time?",
  "How did the number of nations in the women's triple jump change across the Games in the corpus?",
  "How much did the film Jo Jeeta Wohi Sikandar cost to make, and how much did it gross?",
  "Which fencers won the same individual Olympic event at more than one Games?",
];

/** What is happening now, from the last finished step. */
function activity(run) {
  if (run.waiting) return "Waiting for another question to finish";
  if (run.draft) return "Checking the answer";
  const last = run.steps.at(-1);
  if (!last) return "Planning the search";
  if (last.requested) return "Searching TigerGraph";
  return "Writing the answer";
}

export default function Ask({ status, onDoc }) {
  const [question, setQuestion] = useState("");
  const [run, setRun] = useState(null); // {question, steps, draft, record, error, running, waiting}
  const abort = useRef(null);

  async function ask(text) {
    const q = text.trim();
    if (!q || run?.running) return;
    setQuestion(q);
    const controller = new AbortController();
    abort.current = controller;
    setRun({ question: q, steps: [], running: true });
    const update = (change) => setRun((r) => ({ ...r, ...change(r) }));
    try {
      const res = await api("/api/ask", {
        method: "POST", signal: controller.signal,
        headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: q }),
      });
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || "The question couldn't be answered. Try again.");
      const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
      let rest = "";
      let finished = false;
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        const lines = (rest + value).split("\n");
        rest = lines.pop();
        for (const line of lines.filter(Boolean)) {
          const { type, data } = JSON.parse(line);
          if (type === "waiting") update(() => ({ waiting: true }));
          if (type === "step") update((r) => ({ waiting: false, steps: [...r.steps, data] }));
          if (type === "draft") update(() => ({ draft: data }));
          if (type === "answer") { finished = true; update(() => ({ record: data })); }
          if (type === "error") throw new Error(data);
        }
      }
      if (!finished) throw new Error("The connection was lost. Ask again.");
    } catch (err) {
      const message = err.name === "AbortError" ? "Stopped" : err instanceof TypeError ? "The connection was lost. Ask again." : err.message;
      update(() => ({ error: message, draft: null }));
    } finally {
      update(() => ({ running: false }));
    }
  }

  return (
    <div className="ask">
      <form onSubmit={(e) => { e.preventDefault(); ask(question); }}>
        <label htmlFor="question">Ask a question</label>
        <textarea
          id="question" rows={2} maxLength={1000} value={question} onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(question); } }}
          placeholder="Olympic events, films, politicians, or the fictional LA 2028 records"
        />
        <div className="form-row">
          {run?.running
            ? <button type="button" className="primary" onClick={() => abort.current?.abort()}>Stop</button>
            : <button type="submit" className="primary" disabled={!question.trim()}>Ask</button>}
        </div>
      </form>

      {run && (
        <div className="run">
          <div>
            <h2>{run.question}</h2>
            {run.running && !run.record && <Progress text={activity(run)} />}
            {run.error && <p className="error" role="alert">{run.error}</p>}
            {run.record ? <Answer record={run.record} onDoc={onDoc} prices={status} />
              : run.draft && <AnswerText answer={run.draft} onDoc={onDoc} />}
          </div>
          <aside aria-label="Steps">
            <TraceLegend />
            <Trace steps={run.steps} />
          </aside>
        </div>
      )}

      <section className="examples">
        <h2>Examples</h2>
        <ul>{EXAMPLES.map((q) => <li key={q}><button disabled={run?.running} onClick={() => ask(q)}>{q}</button></li>)}</ul>
      </section>
    </div>
  );
}

function Progress({ text }) {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const start = Date.now();
    const timer = setInterval(() => setSeconds(Math.floor((Date.now() - start) / 1000)), 250);
    return () => clearInterval(timer);
  }, []);
  return (
    <div className="progress">
      <span role="status">{text}</span>
      <span aria-hidden="true">{seconds} s</span>
      <div className="bar"><div /></div>
    </div>
  );
}
