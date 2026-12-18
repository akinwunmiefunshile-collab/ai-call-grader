"""Grade a sales-call transcript against a rubric with Claude, and refuse to trust what it cannot prove.

The model returns its grade through a forced tool call, so the output is always structured. Every score
must quote the transcript as evidence. Before a grade is accepted, the grader checks that:

  * every criterion in the rubric was scored, and only those;
  * each score is within that criterion's range;
  * each evidence quote really appears in the transcript (the most common LLM grading failure is a
    confident quote of something nobody said);
  * the total is recomputed locally, never taken from the model.

A grade that fails a check is not thrown away: it is marked needs_human_review with the reasons,
so a person looks at it before it reaches a scoreboard.

usage:
  python grader.py samples/transcript-booked.txt --rubric samples/rubric.json
  python grader.py samples/*.txt --rubric samples/rubric.json --out grades.jsonl
  python grader.py samples/transcript-booked.txt --rubric samples/rubric.json --offline   # no API call

Needs ANTHROPIC_API_KEY in the environment (except with --offline).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field

DEFAULT_MODEL = os.environ.get("GRADER_MODEL", "claude-haiku-5-5")
PASS_MARK = 0.7

SYSTEM = """You grade recorded sales calls for a call-centre coach.
Grade ONLY what is in the transcript. For every criterion give a whole-number score, one short
verbatim quote from the transcript as evidence (copy it exactly, at most 25 words), and one concrete
fix the caller can use on the next call. If the transcript has no evidence for a criterion, score it 0
and use an empty string as the quote. Never invent words that were not said."""


@dataclass
class Criterion:
    id: str
    name: str
    max: int
    guide: str
    signals: list[str] = field(default_factory=list)  # regexes, used only by the --offline stand-in


@dataclass
class Grade:
    file: str
    total: int
    out_of: int
    percent: float
    passed: bool
    scores: list[dict]
    summary: str
    needs_human_review: bool = False
    review_reasons: list[str] = field(default_factory=list)


def load_rubric(path: str) -> list[Criterion]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    crit = [Criterion(**c) for c in data["criteria"]]
    ids = [c.id for c in crit]
    if len(set(ids)) != len(ids):
        raise ValueError("rubric criterion ids must be unique")
    return crit


def grade_tool(rubric: list[Criterion]) -> dict:
    """The tool the model must call. Its schema is the shape of a grade."""
    return {
        "name": "submit_grade",
        "description": "Submit the grade for this call. Call it exactly once.",
        "input_schema": {
            "type": "object",
            "properties": {
                "scores": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "criterion": {"type": "string", "enum": [c.id for c in rubric]},
                            "score": {"type": "integer", "minimum": 0},
                            "evidence": {"type": "string"},
                            "fix": {"type": "string"},
                        },
                        "required": ["criterion", "score", "evidence", "fix"],
                    },
                },
                "summary": {"type": "string", "description": "Two sentences for the caller."},
            },
            "required": ["scores", "summary"],
        },
    }


def rubric_text(rubric: list[Criterion]) -> str:
    return "\n".join(f"- {c.id} ({c.name}, 0-{c.max}): {c.guide}" for c in rubric)


def ask_claude(transcript: str, rubric: list[Criterion], model: str) -> dict:
    import anthropic  # imported here so --offline and the tests need no SDK

    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=model,
        max_tokens=2000,
        system=SYSTEM,
        tools=[grade_tool(rubric)],
        tool_choice={"type": "tool", "name": "submit_grade"},
        messages=[{
            "role": "user",
            "content": f"<rubric>\n{rubric_text(rubric)}\n</rubric>\n\n<transcript>\n{transcript}\n</transcript>",
        }],
    )
    for block in msg.content:
        if block.type == "tool_use" and block.name == "submit_grade":
            return block.input
    raise RuntimeError(f"model did not submit a grade (stop_reason={msg.stop_reason})")


def offline_grade(transcript: str, rubric: list[Criterion]) -> dict:
    """A rule-based stand-in for the model (each criterion's `signals` regexes, caller lines only),
    so the pipeline runs and is testable without an API key. It is not a substitute for the model."""
    said = [l.split(":", 1)[1].strip() for l in transcript.splitlines() if l.lower().startswith("caller:")]
    scores = []
    for c in rubric:
        hit = next((l for l in said for rx in c.signals if re.search(rx, l, re.I)), "")
        scores.append({"criterion": c.id, "score": c.max if hit else 0,
                       "evidence": hit[:150], "fix": "" if hit else f"Missing: {c.name.lower()}."})
    return {"scores": scores, "summary": "Offline rule-based grade (no model call)."}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", s.lower())).strip()


def check(raw: dict, transcript: str, rubric: list[Criterion], file: str) -> Grade:
    """Turn the model's answer into a Grade, flagging anything that cannot be verified."""
    by_id = {c.id: c for c in rubric}
    said = _norm(transcript)
    reasons, scores, seen = [], [], set()
    for s in raw.get("scores", []):
        cid = s.get("criterion")
        if cid not in by_id:
            reasons.append(f"unknown criterion {cid!r}")
            continue
        if cid in seen:
            reasons.append(f"{cid} scored twice")
            continue
        seen.add(cid)
        c = by_id[cid]
        score = s.get("score")
        if not isinstance(score, int) or not 0 <= score <= c.max:
            reasons.append(f"{cid}: score {score!r} outside 0-{c.max}")
            score = max(0, min(c.max, int(score))) if isinstance(score, (int, float)) else 0
        quote = (s.get("evidence") or "").strip()
        if score > 0 and not quote:
            reasons.append(f"{cid}: points given with no evidence")
        elif quote and _norm(quote) not in said:
            reasons.append(f"{cid}: evidence is not in the transcript: {quote[:60]!r}")
        scores.append({**s, "score": score, "max": c.max})
    for cid in by_id.keys() - seen:
        reasons.append(f"{cid}: not scored")
        scores.append({"criterion": cid, "score": 0, "max": by_id[cid].max, "evidence": "", "fix": ""})
    out_of = sum(c.max for c in rubric)
    total = sum(s["score"] for s in scores)
    pct = round(total / out_of, 3) if out_of else 0.0
    order = {c.id: i for i, c in enumerate(rubric)}
    scores.sort(key=lambda s: order[s["criterion"]])
    return Grade(file=file, total=total, out_of=out_of, percent=pct, passed=pct >= PASS_MARK and not reasons,
                 scores=scores, summary=raw.get("summary", ""), needs_human_review=bool(reasons),
                 review_reasons=reasons)


def grade_file(path: str, rubric: list[Criterion], model: str, offline: bool) -> Grade:
    with open(path, encoding="utf-8") as f:
        transcript = f.read()
    raw = offline_grade(transcript, rubric) if offline else ask_claude(transcript, rubric, model)
    return check(raw, transcript, rubric, os.path.basename(path))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("transcripts", nargs="+")
    ap.add_argument("--rubric", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", help="append one JSON line per grade to this file")
    ap.add_argument("--offline", action="store_true", help="keyword stand-in, no API call")
    a = ap.parse_args(argv)
    if not a.offline and not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("set ANTHROPIC_API_KEY, or use --offline")
    rubric = load_rubric(a.rubric)
    flagged = 0
    for path in a.transcripts:
        g = grade_file(path, rubric, a.model, a.offline)
        flagged += g.needs_human_review
        mark = "REVIEW" if g.needs_human_review else ("PASS" if g.passed else "FAIL")
        print(f"{g.file}: {g.total}/{g.out_of} ({g.percent:.0%}) {mark}")
        for r in g.review_reasons:
            print(f"    ! {r}")
        if a.out:
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(g)) + "\n")
    print(f"\n{len(a.transcripts)} graded, {flagged} sent to human review")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
