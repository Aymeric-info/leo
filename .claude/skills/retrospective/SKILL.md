---
name: retrospective
description: Closes a campaign, a wave or a long session on leo/dali-rl by distilling what was learnt into the places the next session reads - the failure-modes catalogue, the experiment card's verdict, dali-rl/docs (with the user's agreement) and Claude's memory (pruned, not grown). Use when the user says a campaign is over, "fais le bilan", "on clôt", "range", or at the end of a night wave.
---

# Retrospective

Knowledge left in a chat or in `dali-rl/outputs/` is lost to the next session. Put each lesson
in exactly one durable place.

## 1. Gather

- The experiment card(s) (`dali-rl/outputs/politic_<a|b>/exp/<campaign>/CARD.md`) and their
  predictions.
- `summarize_run.py` on every arm (and its control), the probes' outputs.
- `git status` / `git diff --stat`: what code changed during the campaign.

## 2. Decide per lesson where it goes

| Lesson | Goes to |
|---|---|
| A failure mechanism with its signature (new, or a known one confirmed or refuted) | `.claude/skills/run-diagnosis/references/failure-modes.md` |
| What the code now does (a new key, term, bank, default) | the module's docstring; its line in `dali-rl/docs/CONTRACTS.md`; the matching `dali-rl/docs/RL/` page, with the user's agreement |
| Numbers and rationale of a choice | `dali-rl/docs/RL/` (never code comments), with the user's agreement |
| A decision still open | said to the user in the report; written where they choose |
| The campaign's verdict | the card's `Verdict` section |
| A user preference about how to work | Claude's memory (feedback), with its why |
| Run names, checkpoint paths, per-arm numbers | stay in the card; never in docs, code or memory |

No new markdown file without the user's consent.

## 3. Prune memory

Memory entries about a closed campaign (run folders, arm lists, intermediate numbers) are noise
for the next session: merge the lasting lesson into the failure-modes catalogue, then delete or
shorten the memory file and its index line. Ask the user before deleting memories they did not
mention.

## 4. Report

Five lines to the user: what was learnt, what changed in the code, what was recorded where, what
was deleted, what is still open.
