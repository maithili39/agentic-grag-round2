import React, { useEffect, useMemo, useState } from "react";
import { Answer, STATUS, StatusBadge, Trace, TraceLegend } from "./parts.jsx";

const STYLES = {
  short_answer: "Short answer", complete_list: "Complete list", count_compare: "Count and compare", trend: "Trend across Games",
  athlete_career: "Athlete career", why: "Why", film_politician: "Films and politicians",
  sources: "Sources that disagree", partial: "Partly answerable", not_in_corpus: "Not in the corpus",
};
const percent = (x) => `${Math.round(x * 1000) / 10}%`;

export default function Results({ onDoc }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [set, setSet] = useState("public");
  const [status, setStatus] = useState("");
  const [search, setSearch] = useState("");
  const [open, setOpen] = useState(null);

  useEffect(() => {
    fetch("/api/results").then((r) => r.json()).then(setData).catch(() => setError("The results couldn't be loaded. Start the server with: .venv/bin/python web/server.py"));
  }, []);

  const answers = data?.sets[set].answers || [];
  const shown = useMemo(() => {
    const words = search.toLowerCase().split(/\s+/).filter(Boolean);
    return answers.filter((a) => (!status || a.status === status)
      && words.every((w) => `${a.qid} ${a.question} ${JSON.stringify(a.answer)}`.toLowerCase().includes(w)));
  }, [answers, status, search]);

  if (error) return <p className="error" role="alert">{error}</p>;
  if (!data) return <p className="working" role="status">Loading results…</p>;
  const m = data.sets[set].metrics;

  return (
    <div className="results">
      <div className="filters">
        <div className="switch" role="group" aria-label="Question set">
          {["public", "hidden"].map((s) => (
            <button key={s} aria-pressed={set === s} onClick={() => { setSet(s); setOpen(null); }}>{s === "public" ? "Public questions" : "Hidden questions"}</button>
          ))}
        </div>
      </div>

      {m && (
        <section className="summary" aria-label="Summary">
          <div className="hero">
            {m.accuracy_pct != null
              ? <><div className="figure">{m.accuracy_pct}%</div><p>of the facts right, by our own grading against the published answers</p></>
              : <><div className="figure small">Not scored yet</div><p>The organisers score these answers with their own key</p></>}
          </div>
          <dl className="tiles">
            <Tile label="Typical time" value={`${(m.latency_ms_p50 / 1000).toFixed(1)} s`} />
            <Tile label="Tokens per question" value={Math.round(m.tokens_per_question_avg).toLocaleString()} />
            <Tile label="Graph queries per question" value={m.tigergraph_queries_per_question_avg.toFixed(1)} />
            <Tile label="Cost for all 50" value={`$${m.cost_usd_total.toFixed(2)}`} />
          </dl>
        </section>
      )}

      {set === "public" && <ByStyle answers={answers} />}

      <section>
        <div className="list-head">
          <h2>Answers</h2>
          <input type="search" value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search questions and answers" aria-label="Search questions and answers" />
          <select value={status} onChange={(e) => setStatus(e.target.value)} aria-label="Status">
            <option value="">Every status</option>
            {Object.entries(STATUS).map(([k, s]) => <option key={k} value={k}>{s}</option>)}
          </select>
          <span className="count">{shown.length} of {answers.length}</span>
        </div>
        {!shown.length && <p className="working">No answers match. Try other words or another status.</p>}
        <ul className="answers">
          {shown.map((a) => (
            <li key={a.qid}>
              <button className="row" aria-expanded={open === a.qid} onClick={() => setOpen(open === a.qid ? null : a.qid)}>
                <span className="row-question">{a.question}</span>
                {a.status !== "answered" && <StatusBadge status={a.status} />}
                {set === "public" && a.score < 1 && <span className="row-score">{percent(a.score)}</span>}
              </button>
              {open === a.qid && (
                <div className="run">
                  <div>
                    <Answer record={a} onDoc={onDoc} />
                    {set === "public" && <Grade answer={a} />}
                  </div>
                  <aside aria-label="Steps"><TraceLegend /><Trace steps={a.trace} /></aside>
                </div>
              )}
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}

const Tile = ({ label, value }) => <div><dt>{label}</dt><dd>{value}</dd></div>;

function Grade({ answer: a }) {
  const wrongStatus = a.expected_status && a.expected_status !== a.status;
  return (
    <p className="grade">
      Graded {percent(a.score ?? 0)}: {a.reason}.
      {wrongStatus && <> The key expects “{(STATUS[a.expected_status] || a.expected_status).toLowerCase()}”.</>}
    </p>
  );
}

/** The kinds of question that lost points; the rest are one line. */
function ByStyle({ answers }) {
  const groups = Object.entries(answers.reduce((g, a) => {
    (g[a.style] ||= []).push(a.score ?? 0);
    return g;
  }, {})).map(([style, scores]) => ({ style, n: scores.length, mean: scores.reduce((x, y) => x + y, 0) / scores.length }))
    .sort((a, b) => a.mean - b.mean || b.n - a.n);
  const below = groups.filter((g) => g.mean < 0.9995);
  const full = groups.length - below.length;
  return (
    <section>
      <h2>Accuracy by kind of question</h2>
      <table className="meters">
        <thead className="sr-only"><tr><th>Kind of question</th><th>Share of facts right</th><th>Accuracy</th><th>Questions</th></tr></thead>
        <tbody>
          {below.map(({ style, n, mean }) => (
            <tr key={style}>
              <th scope="row">{STYLES[style] || style}</th>
              <td className="meter-cell"><div className="meter"><div style={{ width: `${mean * 100}%` }} /></div></td>
              <td className="meter-value">{percent(mean)}</td>
              <td className="meter-n">{n} question{n === 1 ? "" : "s"}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="full">{below.length ? `The other ${full} kinds: 100%` : `All ${full} kinds: 100%`}</p>
    </section>
  );
}
