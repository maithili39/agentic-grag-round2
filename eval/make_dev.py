"""Build eval/dev_questions.jsonl: new questions for measuring generalisation.

    python eval/make_dev.py

The public 50 are used for tuning; these are the held-out check, because the
judges ask questions nobody has seen. Two parts:

* generated: references computed from the graph files (data/graph, built by
  ./build.sh) for the structured styles. Ties, missing values and anything a
  public question already covers are skipped. Several wordings per kind. These
  references share the ingestion's parsing, so they measure the agent's
  retrieval and reasoning, not the parser; parser errors are caught by the
  hand-written part and the public set.
* hand-written: source conflicts, "why" incidents, partial and not-in-corpus
  questions, written from a reading of the documents and checked against the
  corpus (absences verified by full-text search).

Kept apart from the hidden set: a question worded close to a hidden question
(word overlap >= HIDDEN_OVERLAP) or about a person a hidden question names is
left out. The 39 LA 2028 source records are few, so a question written from one
can land near a hidden question built from the same record; such a question
would measure the hidden set rather than generalisation. Question ids are given
before this filter, so the ids of kept questions do not move.

Deterministic: fixed seeds, sorted inputs. This file is evaluation tooling; the
agent never reads it or its output.
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRAPH = ROOT / "data" / "graph"
DATASET = ROOT / "hackathon_dataset_round2" / "hackathon-resources-round2"
OUT = ROOT / "eval" / "dev_questions.jsonl"
IOC = json.loads((ROOT / "eval" / "ioc_codes.json").read_text(encoding="utf-8"))
HIDDEN_OVERLAP = 0.5
_COMMON = {"the", "a", "an", "of", "in", "at", "and", "to", "was", "were", "did", "does", "what", "which",
           "who", "how", "many", "for", "on", "is", "olympics", "olympic", "summer", "winter", "games", "la"}
_NAME = re.compile(r"\b[A-Z][\w'-]+(?: [A-Z][\w'-]+)+\b")
_NOT_A_PERSON = re.compile(r"Olympic|Summer|Winter|Games|LA28|Los Angeles")


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower())) - _COMMON


def _surnames(text: str) -> set[str]:
    """Last words of the multi-word capitalised names in a question (people, mostly)."""
    names = (re.split(r"'s\b", m)[0] for m in _NAME.findall(text))  # "Caleb Tolliver's LA 2028" -> "Caleb Tolliver"
    return {n.split()[-1] for n in names if len(n.split()) > 1 and not _NOT_A_PERSON.search(n)}


def near_hidden(question: str, hidden: list[str]) -> str:
    """Why a question is too close to the hidden set ('' if it is not)."""
    mine = _words(question)
    for h in hidden:
        theirs = _words(h)
        overlap = len(mine & theirs) / max(1, len(mine | theirs))
        if overlap >= HIDDEN_OVERLAP:
            return f"word overlap {overlap:.2f} with a hidden question"
        shared = {n for n in _surnames(question) if re.search(rf"\b{re.escape(n)}\b", h)}
        if shared:
            return f"names {sorted(shared)} as a hidden question does"
    return ""

# ── hand-written ────────────────────────────────────────────────────────────
HANDWRITTEN = [
    # men's sabre: certified register vs one-medal-per-colour legacy feed and an aggregator
    {"question": "How many bronze medals were awarded in the LA 2028 men's sabre, and to whom?",
     "status": "answered", "style": "sources",
     "answer": {"bronze_medals": 2, "bronze": ["Mathis Delaunay", "Marek Wróblewski"]},
     "gold_doc_ids": ["SYN-LA28-040", "SYN-LA28-S021"]},
    {"question": "A medal tracker reported on 18 July 2028 that Marek Wróblewski had lost his sabre bronze. Is that right?",
     "status": "answered", "style": "sources",
     "answer": "No. The fencing jury's certified register (16 July, 22:00 PDT) lists two bronze medallists, Mathis Delaunay and Marek Wróblewski, and says both bronzes are final; the tracker relied on a legacy medal feed that carries only one athlete per medal colour.",
     "facts": ["No: Wróblewski did not lose his bronze",
               "The certified fencing jury register lists two bronze medallists, Delaunay and Wróblewski",
               "The register says both bronze medals are final",
               "The tracker's source was a legacy feed that carries only one athlete per medal colour"],
     "gold_doc_ids": ["SYN-LA28-S001", "SYN-LA28-S021", "SYN-LA28-S033", "SYN-LA28-040"]},
    # table tennis: the same moment in two time zones, misread as a delay
    {"question": "When did the evening men's singles match on table 1 actually start at the LA 2028 Westside Pavilion?",
     "status": "answered", "style": "sources",
     "answer": "At 18:32 PDT on 15 July 2028, according to the venue control desk's signed clock log.",
     "facts": ["The match started at 18:32 PDT", "It started on 15 July 2028"],
     "gold_doc_ids": ["SYN-LA28-S002"]},
    {"question": "A fan blog said the LA 2028 evening men's singles match on table 1 was pushed back a day. Was it?",
     "status": "answered", "style": "sources",
     "answer": "No. The venue schedule's 15 July 18:30 PDT and the international feed's 16 July 01:30 UTC are the same moment in two time zones; the signed clock log shows the match started at 18:32 PDT on 15 July.",
     "facts": ["No, the match was not pushed back",
               "15 July 18:30 PDT and 16 July 01:30 UTC are the same moment in different time zones",
               "The signed clock log shows it started at 18:32 PDT on 15 July"],
     "gold_doc_ids": ["SYN-LA28-S013", "SYN-LA28-S015", "SYN-LA28-S026", "SYN-LA28-S002"]},
    # men's 10 m air rifle: query opened, closed by a signed decision; a later headline repeats the old state
    {"question": "Was Tyler Dorrington barred from the LA 2028 men's 10 metre air rifle?",
     "status": "answered", "style": "sources",
     "answer": "No. An equipment query opened at 07:10 PDT on 16 July was closed by the range chief inspector's signed decision at 08:05 PDT: his rifle seal was valid and he was cleared to start, with no penalty. He won bronze. The 17 July headline reported only the opened query.",
     "facts": ["No, he was not barred",
               "An equipment query on his rifle seal was opened at 07:10 on 16 July",
               "A signed decision at 08:05 PDT closed the query: the seal was valid, he was cleared, no penalty",
               "He won the bronze medal",
               "The headline saying he was barred reported only the opened query, not its outcome"],
     "gold_doc_ids": ["SYN-LA28-S023", "SYN-LA28-S012", "SYN-LA28-S022", "SYN-LA28-S009", "SYN-LA28-070"]},
    {"question": "Who won the bronze medal in the men's 10 metre air rifle at the 2028 Summer Olympics?",
     "status": "answered", "style": "short_answer",
     "answer": {"athlete": "Tyler Dorrington", "noc": "GBR"},
     "gold_doc_ids": ["SYN-LA28-070", "SYN-LA28-S009"]},
    # women's omnium champion: entered for DEN, transfer to NOR effective later
    {"question": "Which nation is Maja Nyborg's 2028 Olympic women's omnium gold credited to?",
     "status": "answered", "style": "sources",
     "answer": "Denmark (DEN). She was entered for Denmark, and Olympic results are credited to the NOC of entry; her transfer to Norway took effect only on 1 February 2029 and earlier results stay with Denmark. A blog listing her as Norwegian uses her current profile.",
     "facts": ["The gold is credited to Denmark (DEN)",
               "She was entered for Denmark, and results are credited to the NOC of entry",
               "Her transfer to Norway took effect on 1 February 2029",
               "Results before the transfer stay credited to Denmark",
               "The source listing her as Norwegian uses her current profile"],
     "gold_doc_ids": ["SYN-LA28-S010", "SYN-LA28-S032", "SYN-LA28-S006", "SYN-LA28-031"]},
    {"question": "Since when has Maja Nyborg's sporting nationality been Norwegian, according to the corpus?",
     "status": "answered", "style": "sources",
     "answer": "Since 1 February 2029, when the approved transfer from Denmark to Norway took effect.",
     "facts": ["Since 1 February 2029", "It was an approved federation transfer from Denmark to Norway"],
     "gold_doc_ids": ["SYN-LA28-S032"]},
    # 10,000 m 9,000 m split: missing, projected, uncertifiable
    {"question": "What was Caleb Tolliver's official 9,000 metre split in the LA 2028 men's 10,000 metres?",
     "status": "not_in_corpus", "style": "not_in_corpus", "answer": None,
     "note": "The sensor packet is missing and the timing jury certifies no 9,000 m split; 23:43.10 is a model projection.",
     "gold_doc_ids": ["SYN-LA28-S008", "SYN-LA28-S018", "SYN-LA28-S019"]},
    {"question": "Which of Caleb Tolliver's LA 2028 10,000 metres timings are official, and which are not?",
     "status": "answered", "style": "sources",
     "answer": "Official: the 8,000 m split of 21:04.60 from the official timing data, and the finish time of 26:28.42, certified and confirmed by the timing jury. Not official: the 9,000 m figure of 23:43.10, a coaching memo's projection; no 9,000 m split can be certified because the sensor packet is missing.",
     "facts": ["The 8,000 m split of 21:04.60 is official timing data",
               "The finish time of 26:28.42 is certified and confirmed by the timing jury",
               "The 9,000 m figure of 23:43.10 is only a projection from a coaching analytics memo",
               "No 9,000 m split can be certified because the sensor packet is missing"],
     "gold_doc_ids": ["SYN-LA28-S008", "SYN-LA28-S018", "SYN-LA28-S019"]},
    # Tursunov archers: relationship never recorded
    {"question": "Are the LA 2028 archery medallists Timur Tursunov and Aigerim Tursunov siblings?",
     "status": "not_in_corpus", "style": "not_in_corpus", "answer": None,
     "note": "Only a fan post speculates; the registration database does not record a family relationship and the delegation does not comment.",
     "gold_doc_ids": ["SYN-LA28-S007", "SYN-LA28-S035", "SYN-LA28-S020"]},
    {"question": "Which medals did athletes named Tursunov win in archery at the 2028 Summer Olympics?",
     "status": "answered", "style": "complete_list",
     "answer": [{"athlete": "Timur Tursunov", "event": "Men's individual", "medal": "gold"},
                {"athlete": "Aigerim Tursunov", "event": "Women's individual", "medal": "bronze"}],
     "note": "Dilnoza Tursunov (KGZ) finished fifth and won no medal.",
     "gold_doc_ids": ["SYN-LA28-001", "SYN-LA28-002"]},
    # women's 25 m pistol: badges vs starters
    {"question": "How many athletes competed in the women's 25 metre pistol at the 2028 Summer Olympics?",
     "status": "answered", "style": "sources", "answer": {"competitors": 36},
     "note": "A bulletin's 38 counts badges, two of them officials'.",
     "gold_doc_ids": ["SYN-LA28-077", "SYN-LA28-S017"]},
    {"question": "Why did a local bulletin say 38 athletes competed in the LA 2028 women's 25 m pistol?",
     "status": "answered", "style": "sources",
     "answer": "It counted the 38 badges scanned into the preparation area, which included 2 officials' badges (36 competitor badges); the shooting jury's starters record and the event article both give 36 competitors.",
     "facts": ["The 38 is the number of badges scanned into the preparation area",
               "The badges were 36 competitors' and 2 officials'",
               "The jury's official starters record gives 36 competitors",
               "The event article also gives 36 competitors"],
     "gold_doc_ids": ["SYN-LA28-S014", "SYN-LA28-S025", "SYN-LA28-S017", "SYN-LA28-077"]},
    # men's triathlon: binding move vs an automated ticket email
    {"question": "When did the LA 2028 men's triathlon final start?",
     "status": "answered", "style": "sources",
     "answer": "At 09:00 PDT on 30 July 2028. It was moved from 29 July, 19:00 PDT by a binding extreme-heat bulletin issued on 28 July.",
     "facts": ["It started at 09:00 PDT on 30 July 2028",
               "It had been scheduled for 29 July at 19:00 PDT",
               "A binding bulletin issued on 28 July moved it because of extreme heat"],
     "gold_doc_ids": ["SYN-LA28-S034", "SYN-LA28-S038", "SYN-LA28-S029", "SYN-LA28-093"]},
    {"question": "An LA28 ticket email sent on 29 July 2028 gives the men's triathlon final as 29 July at 19:00. Was the final held then?",
     "status": "answered", "style": "sources",
     "answer": "No. The automated email repeated the superseded schedule; the binding heat bulletin of 28 July moved the final to 30 July at 09:00 PDT, and the race director's signed log confirms it started then.",
     "facts": ["No, it was not held then",
               "The email repeats the superseded schedule",
               "A binding bulletin of 28 July moved the final to 30 July at 09:00 PDT",
               "The race director's signed log confirms the 30 July 09:00 start"],
     "gold_doc_ids": ["SYN-LA28-S036", "SYN-LA28-S034", "SYN-LA28-S038"]},
    # the public men's 100 m cluster, asked a new way
    {"question": "Did Aurélien Bouchardy win a medal in the men's 100 metres at the 2028 Summer Olympics?",
     "status": "answered", "style": "sources",
     "answer": "No. The signed photo-finish jury result, effective at 22:15 PDT on 23 July 2028, places him fourth; he was third only on the provisional scoreboard and in a blog that copied it.",
     "facts": ["No, he did not win a medal",
               "The signed photo-finish jury result places him fourth",
               "The jury result took effect at 22:15 PDT on 23 July 2028",
               "He was third only on the provisional scoreboard (and a blog copying it)"],
     "gold_doc_ids": ["SYN-LA28-S031", "SYN-LA28-S011", "SYN-LA28-S016"]},
    # "why" questions answered only by article text
    {"question": "Why was the podium of the men's shot put at the 2028 Summer Olympics changed?",
     "status": "answered", "style": "why",
     "answer": "Bastian Brandauer (AUT) finished first but was disqualified the day after the final for using a non-compliant implement found at post-event inspection; the medals were reallocated: gold Lorenzo Scarpellini, silver Haoran Shen, bronze Thiago Valadares.",
     "facts": ["Bastian Brandauer (AUT) originally finished first",
               "He was disqualified the day after the final",
               "The reason was a non-compliant implement found at post-event inspection",
               "Lorenzo Scarpellini was upgraded to gold",
               "Haoran Shen was upgraded to silver",
               "Thiago Valadares was upgraded to bronze"],
     "gold_doc_ids": ["SYN-LA28-011"]},
    {"question": "What interrupted the men's keirin at the 2028 Summer Olympics, and what was done about it?",
     "status": "answered", "style": "why",
     "answer": "A power failure at the venue interrupted the semi-finals for 47 minutes; all affected contests were restarted from the beginning.",
     "facts": ["A power failure at the venue interrupted the semi-finals",
               "The interruption lasted 47 minutes",
               "All affected contests were restarted from the beginning"],
     "gold_doc_ids": ["SYN-LA28-027"]},
    {"question": "Why was the opening round of the women's 10 metre air rifle at the 2028 Summer Olympics delayed?",
     "status": "answered", "style": "why",
     "answer": "It was delayed by ninety minutes because coastal fog reduced visibility below the minimum required.",
     "facts": ["The opening round was delayed by ninety minutes",
               "Coastal fog reduced visibility below the required minimum"],
     "gold_doc_ids": ["SYN-LA28-076"]},
    {"question": "Who originally finished first in the women's 5000 metres at the 2028 Summer Olympics, and who was awarded the gold?",
     "status": "answered", "style": "why",
     "answer": {"originally_first": "Elin Kjellberg", "gold": "Ye-jin Gil"},
     "gold_doc_ids": ["SYN-LA28-015"]},
    # absent from the corpus (verified by full-text search)
    {"question": "Who won the men's marathon at the 2028 Summer Olympics?",
     "status": "not_in_corpus", "style": "not_in_corpus", "answer": None,
     "note": "No LA 2028 marathon article exists.", "gold_doc_ids": []},
    {"question": "What was the attendance at the men's 100 metres final at the 2028 Summer Olympics?",
     "status": "not_in_corpus", "style": "not_in_corpus", "answer": None,
     "note": "No LA 2028 document gives attendance or spectator numbers.", "gold_doc_ids": []},
]

# ── generated ───────────────────────────────────────────────────────────────


def load_graph():
    V = defaultdict(dict)
    for line in (GRAPH / "vertices.jsonl").open(encoding="utf-8"):
        v = json.loads(line)
        V[v["type"]][v["id"]] = v
    E = defaultdict(list)
    for line in (GRAPH / "edges.jsonl").open(encoding="utf-8"):
        e = json.loads(line)
        E[e["type"]].append(e)
    return V, E


# The graph's team_event flag misses some team events (pairs, crews,
# tournaments), so generated individual-event questions also filter by name.
TEAMISH = re.compile(r"team|relay|pair|doubles|double sculls|\bfour\b|\beight\b|[KC]-[248]|two-man|four-man|"
                     r"duet|synchron|tournament|group|madison|quadruple|coxless|coxed|beach volleyball|mixed",
                     re.I)
# Infobox artefacts: two names run together ("SinkovićValent"), a rider with
# a horse, a nation in an athlete field.
MANGLED = re.compile(r"[a-zà-ÿ][A-Z]|/|&| on [A-Z]")


def individual(e: dict) -> bool:
    return not e["team_event"] and not TEAMISH.search(e["event_name"]) and e["sport"] != "Equestrian"


def clean_name(name: str) -> bool:
    return bool(name) and not MANGLED.search(name) and name not in IOC and not any(
        name in names for names in IOC.values() if isinstance(names, list))


def name_words(name: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", name.lower()) if w not in {"men", "women", "s", "metre", "metres"}}


def has_variant(events_here: list[dict], series_name: str) -> bool:
    """Another event in that Games and sport with a similar name: the series may be filed under two names."""
    target = name_words(series_name)
    return any(len(target & name_words(e["event_name"])) >= max(1, (2 * len(target)) // 3) for e in events_here)


def lc(name: str) -> str:
    return name[:1].lower() + name[1:] if name and not name[:2].isupper() else name


def country(noc: str) -> str:
    name = (IOC.get(noc) or [noc])[0]
    return f"the {name}" if name in {"Netherlands", "United States", "Czech Republic", "Philippines", "Bahamas",
                                     "Unified Team", "Dominican Republic", "Soviet Union"} else name


def games_phrase(year: int, season: str) -> str:
    return f"the {year} {season} Olympics"


def generate(V, E, public: list[dict]) -> list[dict]:
    events = V["Event"]
    pub_docs = {d for q in public for d in q["gold_doc_ids"]}
    pub_text = " ".join(q["question"] for q in public)
    pub_series = {events[d]["series_id"] for d in pub_docs if d in events}
    pub_games_sport = {(events[d]["games_id"], events[d]["sport"]) for d in pub_docs if d in events}
    out: list[dict] = []

    def add(kind, style, question, answer, gold, status="answered", **extra):
        out.append({"question": question, "status": status, "answer": answer, "style": style,
                    "gold_doc_ids": sorted(set(gold)), "source": f"generated:{kind}", **extra})

    by_series = defaultdict(list)
    by_games_sport = defaultdict(list)
    for e in events.values():
        by_series[e["series_id"]].append(e)
        by_games_sport[(e["games_id"], e["sport"])].append(e)

    # 1. trends across Games
    rng = random.Random(1)
    cands = []
    for sid, evs in sorted(by_series.items()):
        years = [e["year"] for e in evs]
        if sid in pub_series or len(evs) < 5 or len(set(years)) != len(years):
            continue
        if any(e.get("nations") in (None, "") for e in evs):
            continue
        n = [e["nations"] for e in evs]
        if n.count(max(n)) != 1 or n.count(min(n)) != 1:
            continue
        # every Games of the season in the span must either have this series or nothing like it
        have = {e["games_id"] for e in evs}
        lo, hi = min(years), max(years)
        gaps = [g for g in V["Games"].values() if g["season"] == evs[0]["season"] and lo < g["year"] < hi
                and g["id"] not in have]
        if any(has_variant(by_games_sport[(g["id"], evs[0]["sport"])], V["EventSeries"][sid]["name"]) for g in gaps):
            continue
        cands.append(sid)
    templates = [
        "How many nations took part in the {sport} {event} at each {season} Olympics in the corpus, and which edition had the most and which the fewest?",
        "Trace the number of competing nations in the Olympic {sport} {event} across every edition in the corpus, naming the peak and the low point.",
        "For each Games in the corpus, how many countries competed in the {event} ({sport})? Identify the highest and the lowest.",
    ]
    for i, sid in enumerate(rng.sample(cands, 6)):
        evs = sorted(by_series[sid], key=lambda e: e["year"])
        s = V["EventSeries"][sid]
        rows = [{"year": e["year"], "nations": e["nations"]} for e in evs]
        add("trend", "trend", templates[i % 3].format(sport=s["sport"].lower(), event=lc(s["name"]), season=s["season"]),
            {"rows": rows, "max_year": max(rows, key=lambda r: r["nations"])["year"],
             "min_year": min(rows, key=lambda r: r["nations"])["year"]}, [e["id"] for e in evs])

    # 2. most / fewest nations among a sport's events at one Games
    rng = random.Random(2)
    cands = []
    for key, evs in sorted(by_games_sport.items()):
        evs = [e for e in evs if e.get("nations") not in (None, "")]
        if key in pub_games_sport or len(evs) < 6:
            continue
        n = [e["nations"] for e in evs]
        for direction in ("most", "fewest"):
            target = max(n) if direction == "most" else min(n)
            if n.count(target) == 1:
                cands.append((key, direction))
    templates = ["Which {sport} event at {games} had the {direction} participating nations, and how many?",
                 "At {games}, which {sport} event drew the {direction} countries, and how many took part?"]
    for i, (key, direction) in enumerate(rng.sample(cands, 6)):
        evs = [e for e in by_games_sport[key] if e.get("nations") not in (None, "")]
        pick = (max if direction == "most" else min)(evs, key=lambda e: e["nations"])
        add("extreme", "count_compare",
            templates[i % 2].format(sport=key[1].lower(), games=games_phrase(pick["year"], pick["season"]), direction=direction),
            # supporting document: the winning event only, as in the public set (pub-025, pub-026)
            {"event": pick["event_name"], "nations": pick["nations"]}, [pick["id"]])

    # 3. nation with the most golds in a sport at one Games; 4. every event a nation won
    gold_by = defaultdict(lambda: defaultdict(list))
    for w in E["WON_BY_NATION"]:
        if w["medal"] == "gold" and w["from"] in events:
            e = events[w["from"]]
            gold_by[(e["games_id"], e["sport"])][w["to"]].append(e)
    rng = random.Random(3)
    cands = []
    for key, by_noc in sorted(gold_by.items()):
        if key in pub_games_sport or len(by_games_sport[key]) < 5:
            continue
        counts = sorted(((len(v), k) for k, v in by_noc.items()), reverse=True)
        if counts[0][0] >= 2 and (len(counts) == 1 or counts[0][0] > counts[1][0]):
            cands.append(key)
    templates = ["Which nation won the most {sport} gold medals at {games}, and how many?",
                 "Which country topped the {sport} gold count at {games}, and with how many titles?"]
    for i, key in enumerate(rng.sample(cands, 5)):
        noc, evs = max(gold_by[key].items(), key=lambda kv: len(kv[1]))
        e0 = evs[0]
        add("most_golds", "count_compare",
            templates[i % 2].format(sport=key[1].lower(), games=games_phrase(e0["year"], e0["season"])),
            {"noc": noc, "golds": len(evs)}, [e["id"] for e in evs])
    rng = random.Random(4)
    cands = []
    for key, by_noc in sorted(gold_by.items()):
        if key in pub_games_sport:
            continue
        for noc, evs in sorted(by_noc.items()):
            if 3 <= len(evs) <= 8 and noc in IOC and all(individual(e) and not e.get("gold2") and clean_name(e.get("gold", ""))
                                                          for e in evs):
                cands.append((key, noc))
    templates = ["List every {sport} event at {games} that {country} won, with the winner of each.",
                 "Which {sport} events did {country} win at {games}? Name the gold medallist in each."]
    for i, (key, noc) in enumerate(rng.sample(cands, 5)):
        evs = sorted(gold_by[key][noc], key=lambda e: e["event_name"])
        add("nation_wins", "complete_list",
            templates[i % 2].format(sport=key[1].lower(), games=games_phrase(evs[0]["year"], evs[0]["season"]), country=country(noc)),
            [{"event": e["event_name"], "gold": e["gold"]} for e in evs], [e["id"] for e in evs])

    # 5. athlete careers (individual medals only, athletes with no team medals)
    medals = defaultdict(list)
    for m in E["MEDAL"]:
        if m["from"] in events:
            medals[m["to"]].append((events[m["from"]], m["medal"]))
    rng = random.Random(5)
    cands = []
    for aid, ms in sorted(medals.items()):
        name = V["Athlete"].get(aid, {}).get("name", "")
        if not clean_name(name) or name in pub_text or not all(individual(e) for e, _ in ms):
            continue
        games = {e["games_id"] for e, _ in ms}
        if 3 <= len(ms) <= 6 and len(games) >= 2 and len({(e["id"]) for e, _ in ms}) == len(ms):
            cands.append(aid)
    templates = ["What Olympic medals does the corpus record for {name}? Give year, event and medal.",
                 "List every Olympic medal {name} won according to the corpus, with the year and event.",
                 "Trace {name}'s Olympic medal record in the corpus: year, event and medal colour."]
    for i, aid in enumerate(rng.sample(cands, 6)):
        ms = sorted(medals[aid], key=lambda x: (x[0]["year"], x[0]["event_name"]))
        add("career", "athlete_career", templates[i % 3].format(name=V["Athlete"][aid]["name"]),
            [{"year": e["year"], "event": e["event_name"], "medal": m} for e, m in ms], [e["id"] for e, _ in ms])

    # 6. repeat winners of the same individual event within a sport
    wins = defaultdict(lambda: defaultdict(list))
    for aid, ms in medals.items():
        for e, m in ms:
            if m == "gold" and individual(e) and clean_name(V["Athlete"].get(aid, {}).get("name", "")):
                wins[(e["sport"], e["season"])][(aid, e["series_id"])].append(e)
    pub_sports = {events[d]["sport"] for d in pub_docs if d in events and d.startswith("Q")}
    rng = random.Random(6)
    cands = []
    for key, by in sorted(wins.items()):
        rep = {k: v for k, v in by.items() if len({e["year"] for e in v}) >= 2}
        if key[0] not in {"Judo", "Fencing", "Snowboarding"} and 2 <= len(rep) <= 6:
            cands.append(key)
    for key in rng.sample(cands, min(3, len(cands))):
        rep = {k: v for k, v in wins[key].items() if len({e["year"] for e in v}) >= 2}
        items = sorted(({"athlete": V["Athlete"][aid]["name"], "event": V["EventSeries"][sid]["name"],
                         "years": sorted({e["year"] for e in evs})} for (aid, sid), evs in rep.items()),
                       key=lambda x: x["athlete"])
        add("repeat_winners", "complete_list",
            f"According to the corpus, which {key[0].lower()} athletes won the same individual Olympic event at more than one {key[1]} Games? Give the event and the years.",
            items, [e["id"] for evs in rep.values() for e in evs])
    del pub_sports

    # 7. films
    films, people = V["Film"], V["Person"]
    directed = defaultdict(list)
    film_directors = defaultdict(list)
    for d in E["DIRECTED_BY"]:
        if d["from"] in films:
            directed[d["to"]].append(films[d["from"]])
            film_directors[d["from"]].append(d["to"])
    rng = random.Random(7)
    cands = []
    for pid, fs in sorted(directed.items()):
        name = people.get(pid, {}).get("name", "")
        if name and name not in ("Ron Howard", "Steven Spielberg") and len(fs) >= 4:
            years = sorted(f["year"] for f in fs)
            cut = years[-3] - 1  # films after the third-latest year minus one: 3 or a few more
            after = [f for f in fs if f["year"] > cut]
            if 2 <= len(after) <= 5 and len({f["year"] for f in fs}) == len(fs):
                cands.append((pid, cut))
    for pid, cut in rng.sample(cands, 2):
        after = sorted((f for f in directed[pid] if f["year"] > cut), key=lambda f: f["year"])
        add("director_films", "film_politician",
            f"Which films directed by {people[pid]['name']} that have their own article in the corpus were released after {cut}? Give title and year.",
            [{"film": f["title"], "year": f["year"]} for f in after], [f["id"] for f in after])
    ratio_cands = []
    for pid, fs in sorted(directed.items()):
        name = people.get(pid, {}).get("name", "")
        ok = [f for f in fs if f.get("budget_low") and f.get("gross_low") and f["budget_low"] == f["budget_high"]
              and f["gross_low"] == f["gross_high"] and f.get("budget_currency") == f.get("gross_currency")]
        if name and name not in ("Ron Howard", "Steven Spielberg") and len(ok) >= 3 and len(ok) == len(fs):
            r = sorted(((f["gross_low"] / f["budget_low"], f["title"], f["id"]) for f in ok), reverse=True)
            if r[0][0] > 1.1 * r[1][0]:
                ratio_cands.append((pid, r[0]))
    for pid, top in random.Random(8).sample(ratio_cands, min(2, len(ratio_cands))):
        add("film_ratio", "film_politician",
            f"Which {people[pid]['name']} film in the corpus earned the highest box-office gross relative to its budget?",
            top[1], [f["id"] for f in directed[pid]])

    # 8. politicians: predecessor and successor
    terms = V["OfficeTerm"]
    by_holder_office = defaultdict(list)
    for t in terms.values():
        by_holder_office[(t["holder"], t["office_key"])].append(t)
    rng = random.Random(9)
    cands = [t for t in sorted(terms.values(), key=lambda t: t["id"])
             if t.get("office_stated") and t.get("predecessor") and t.get("successor")
             and len(by_holder_office[(t["holder"], t["office_key"])]) == 1
             and t["holder"] not in pub_text and "\n" not in t["office"]]
    def office(t: dict) -> str:
        return re.sub(r"^\d+(?:st|nd|rd|th)\s+", "", t["office"])  # "78th Mayor of Richmond" -> "Mayor of Richmond"

    for i, t in enumerate(rng.sample(cands, 2)):
        q = (f"Who succeeded {t['holder']} as {office(t)}, and whom had {t['holder']} succeeded in that office?" if i == 0 else
             f"Who came immediately before and immediately after {t['holder']} as {office(t)}?")
        add("office_neighbours", "film_politician", q,
            {"successor": t["successor"], "predecessor": t["predecessor"]}, [t["doc_id"]])
    chains = []
    for t in cands:
        prev = by_holder_office.get((t["predecessor"], t["office_key"]), [])
        if len(prev) == 1 and prev[0].get("predecessor"):
            chains.append((t, prev[0]))
    used_holders = {q["question"] for q in out}
    chains = [(t, p) for t, p in chains if not any(t["holder"] in q for q in used_holders)]
    for t, p in random.Random(10).sample(chains, min(2, len(chains))):
        add("office_chain", "film_politician",
            f"Who preceded {t['holder']} as {office(t)}, and who had preceded that person?",
            [t["predecessor"], p["predecessor"]], [t["doc_id"], p["doc_id"]])

    # 9. short answers: a count; the winner at the next/previous Games
    rng = random.Random(11)
    singles = [e for e in sorted(events.values(), key=lambda e: e["id"])
               if e.get("competitors") and e["series_id"] not in pub_series and individual(e)]
    for e in rng.sample(singles, 2):
        add("competitors", "short_answer",
            f"How many athletes competed in the {e['sport'].lower()} {lc(e['event_name'])} at {games_phrase(e['year'], e['season'])}?",
            e["competitors"], [e["id"]])
    nxt = {x["from"]: x["to"] for x in E["NEXT_EDITION"]}
    prv = {v: k for k, v in nxt.items()}
    rng = random.Random(12)
    pairs = []
    for sid, evs in sorted(by_series.items()):
        by_games = {e["games_id"]: e for e in evs}
        for g, e in sorted(by_games.items()):
            if sid in pub_series or not individual(e) or e.get("gold2") or not clean_name(e.get("gold", "")):
                continue
            if g in prv and prv[g] in by_games:
                pairs.append((e, by_games[prv[g]], "after"))
    for target, anchor, _ in rng.sample(pairs, 2):
        add("games_step", "short_answer",
            f"Who won the {target['sport'].lower()} {lc(target['event_name'])} at the {target['season']} Olympics held immediately after {anchor['year']}?",
            target["gold"], [target["id"]])

    # 10. partly answerable: four Games asked, one has no article for the event
    games = {g["id"]: g for g in V["Games"].values()}
    per_games = defaultdict(int)
    for e in events.values():
        per_games[e["games_id"]] += 1
    corpus_text = {}
    for line in (DATASET / "corpus.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        corpus_text[d["doc_id"]] = d["text"]
    rng = random.Random(13)
    cands = []
    for sid, evs in sorted(by_series.items()):
        if sid in pub_series or len(evs) < 3 or not all(individual(e) and not e.get("gold2") and clean_name(e.get("gold", ""))
                                                        for e in evs):
            continue
        season = evs[0]["season"]
        have = {e["year"] for e in evs}
        lo, hi = min(have), max(have)
        missing = [g["year"] for g in games.values() if g["season"] == season and lo < g["year"] < hi
                   and g["year"] not in have and per_games[g["id"]] >= 50]
        for y in missing:
            gid = next(g["id"] for g in games.values() if g["season"] == season and g["year"] == y)
            if has_variant(by_games_sport[(gid, evs[0]["sport"])], V["EventSeries"][sid]["name"]):
                continue  # probably present under another name: not a real gap
            # the next edition's article must not name the missing year's champion
            later = sorted((e for e in evs if e["year"] > y), key=lambda e: e["year"])
            text = corpus_text.get(later[0]["id"], "") if later else ""
            if re.search(r"defending|reigning|title holder", text, re.I):
                continue
            cands.append((sid, y))
    for sid, y in rng.sample(cands, 3):
        evs = sorted(by_series[sid], key=lambda e: e["year"])
        near = sorted(evs, key=lambda e: abs(e["year"] - y))[:3]
        years = sorted([e["year"] for e in near] + [y])
        s = V["EventSeries"][sid]
        found = [{"year": e["year"], "gold": e["gold"]} for e in sorted(near, key=lambda e: e["year"])]
        add("partial_years", "partial",
            f"Who won the {s['sport'].lower()} {lc(s['name'])} at the {', '.join(map(str, years[:-1]))} and {years[-1]} {s['season']} Olympics?",
            {"found": found, "not_in_corpus": [y]}, [e["id"] for e in near], status="partial",
            facts=[f"States that the {y} winner is not recorded in the corpus"], struct_key="found")
    return out


def main() -> None:
    V, E = load_graph()
    public = [json.loads(line) for line in (DATASET / "questions_public.jsonl").open(encoding="utf-8")]
    corpus_ids = {json.loads(line)["doc_id"] for line in (DATASET / "corpus.jsonl").open(encoding="utf-8")}
    rows = [{**q, "source": "handwritten"} for q in HANDWRITTEN] + generate(V, E, public)
    for q in rows:
        bad = [d for d in q["gold_doc_ids"] if d not in corpus_ids]
        assert not bad, f"unknown doc ids {bad} in {q['question']}"
    hidden_path = DATASET / "questions_hidden.jsonl"
    hidden = [json.loads(line)["question"] for line in hidden_path.open(encoding="utf-8")] \
        if hidden_path.exists() else []
    seen, kept, dropped = set(), [], []
    for i, q in enumerate(rows, 1):
        assert q["question"] not in seen, q["question"]
        seen.add(q["question"])
        why = near_hidden(q["question"], hidden)
        (dropped if why else kept).append((f"dev-{i:03d}", q, why))
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for qid, q, _ in kept:
            f.write(json.dumps({"qid": qid, **q}, ensure_ascii=False) + "\n")
    by_style = defaultdict(int)
    for _, q, _ in kept:
        by_style[q["style"]] += 1
    print(f"wrote {len(kept)} questions to {OUT.relative_to(ROOT)}: {dict(sorted(by_style.items()))}")
    for qid, q, why in dropped:
        print(f"  left out {qid} ({why}): {q['question']}")


if __name__ == "__main__":
    main()
