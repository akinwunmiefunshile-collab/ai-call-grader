# AI Call Grader

Grades sales-call transcripts against a rubric with Claude, and **refuses to trust a grade it cannot prove**.

I built the production version of this inside a call-centre CRM, where every practice call and live call a caller makes is scored and coached. That code is private, so this repo is a clean, standalone rebuild of the core idea.

## The problem it solves

LLM graders fail in a quiet way: they hand out points with a confident quote of something **nobody said**. If those scores go straight onto a leaderboard, callers get coached on fiction. This grader treats the model's answer as a claim to be checked, not a fact.

## How it works

```
transcript + rubric ──► Claude (forced tool call: submit_grade) ──► checks ──► grade
                                                                     │
                                                    fails a check ───┴──► needs_human_review
```

1. **Structured output by construction.** The model must answer through a `submit_grade` tool whose JSON schema is built from the rubric (criterion ids are an `enum`), so there is no free-text parsing.
2. **Evidence or no points.** Every score carries a verbatim quote. The grader normalises case and punctuation and confirms the quote is really in the transcript.
3. **Range and coverage checks.** Each criterion must be scored exactly once and within its range; out-of-range scores are clamped and flagged.
4. **The total is recomputed locally.** A model-reported total is never used.
5. **Human in the loop.** Anything that fails a check is kept but marked `needs_human_review` with the reasons, instead of silently passing or being dropped.

## Run it

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...            # never commit it
python grader.py samples/*.txt --rubric samples/rubric.json --out grades.jsonl
```

No key? `--offline` swaps the model for a rule-based stand-in (each rubric line's `signals` regexes), so the whole pipeline runs end to end:

```text
$ python grader.py samples/*.txt --rubric samples/rubric.json --offline
transcript-booked.txt: 13/13 (100%) PASS
transcript-missed.txt: 0/13 (0%) FAIL

2 graded, 0 sent to human review
```

The model defaults to `claude-haiku-5-5` (fast and cheap for high-volume grading); set `GRADER_MODEL` or `--model` to change it.

## Tests

```bash
python -m unittest discover -s tests -v
```

10 tests, no network: invented quotes are caught, quote matching ignores case and punctuation, out-of-range scores are clamped and flagged, missing criteria score zero, totals are recomputed, the forced tool call is sent correctly, and the offline run writes JSONL.

## Rubric format

```json
{"criteria": [
  {"id": "close", "name": "Asks for the meeting with two times", "max": 3,
   "guide": "Caller asks for the meeting offering two specific day and time choices, then confirms.",
   "signals": ["\\bor\\b.*\\b(work|better)\\b.*\\?"]}
]}
```

`guide` is what the model grades against; `signals` is only used by `--offline`.

The sample transcripts are fictional.

---
Built by **Akinwunmi Efunshile** · MIT licence
