import React, { useRef, useState } from "react";
import { Answer, Trace, TraceLegend } from "./parts.jsx";

const EXAMPLES = [
  "When did the LA 2028 men's triathlon final start, and why do some sources give another time?",
  "How did the number of nations in the women's triple jump change across the Games in the corpus?",
  "How much did the film Jo Jeeta Wohi Sikandar cost to make, and how much did it gross?",
  "Which fencers won the same individual Olympic event at more than one Games?",
];

export default function Ask({ status, onDoc }) {
  const [question, setQuestion] = useState("");
  const [run, setRun] = useState(null); // {question, steps, record, error, running}
  const abort = useRef(null);

  async function ask(e) {
    e?.preventDefault();
    const q = question.trim();
    if (!q || run?.running) return;
    const controller = new AbortController();
    abort.current = controller;
    setRun({ question: q, steps: [], running: true });
    const update = (change) => setRun((r) => ({ ...r, ...change(r) }));
    try {
      const res = await fetch("/api/ask", {
        method: "POST", signal: controller.signal,
        headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: q }),
      });
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || "The server couldn't answer.");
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
          if (type === "step") update((r) => ({ steps: [...r.steps, data] }));
          if (type === "answer") { finished = true; update(() => ({ record: data })); }
          if (type === "error") throw new Error(data);
        }
      }
      if (!finished) throw new Error("The connection closed before the answer was ready. Ask again.");
    } catch (err) {
      const message = err.name === "AbortError" ? "Stopped." : err instanceof TypeError
        ? "The server isn't running. Start it with: .venv/bin/python web/server.py" : err.message;
      update(() => ({ error: message }));
    } finally {
      update(() => ({ running: false }));
    }
  }

  return (
    <div className="ask">
      <form onSubmit={ask}>
        <label htmlFor="question">Ask a question</label>
        <textarea
          id="question" rows={2} maxLength={1000} value={question} onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) ask(e); }}
          placeholder="Olympic events, films, politicians, or the fictional LA 2028 records"
        />
        <div className="form-row">
          {run?.running
            ? <button type="button" className="primary" onClick={() => abort.current?.abort()}>Stop</button>
            : <button type="submit" className="primary" disabled={!question.trim()}>Ask</button>}
          <span className="hint">About 10 seconds and 2 cents each</span>
        </div>
      </form>

      {!run ? (
        <section className="examples">
          <h2>Examples</h2>
          <ul>{EXAMPLES.map((q) => <li key={q}><button onClick={() => setQuestion(q)}>{q}</button></li>)}</ul>
        </section>
      ) : (
        <div className="run">
          <div>
            <h2>{run.question}</h2>
            {run.error && <p className="error" role="alert">{run.error}</p>}
            {run.record && <Answer record={run.record} onDoc={onDoc} prices={status} />}
            {run.running && !run.record && <p className="working" role="status">Working…</p>}
          </div>
          <aside aria-label="Steps">
            <TraceLegend />
            <Trace steps={run.steps} />
          </aside>
        </div>
      )}
    </div>
  );
}
