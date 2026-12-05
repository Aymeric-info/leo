---
name: literature-search
description: Finds, reads and weighs research papers for the leo work (RL for manipulation and tool use, grasping, robotic painting and drawing, stroke-based rendering, model-based RL and world models, analytic policy gradients, curriculum and task sampling, reset distributions, sim2real for low-cost arms) with arXiv, Semantic Scholar and OpenAlex, and turns them into a sourced digest of what transfers to this codebase. Use when the user asks for papers, a state of the art, "ce qui se fait", a method from the literature, or to check a claim against a paper.
---

# Literature search

## Tool

```powershell
$py = "C:\il_test\env_isaaclab\Scripts\python.exe"; $S = ".claude\skills\literature-search\scripts\papers.py"
& $py $S search "<topic words>" [--limit 10] [--since 2021] [--sources arxiv,s2,openalex]
& $py $S show <arXiv id | DOI | S2 id>      # abstract + links (html/pdf for arXiv)
& $py $S cites <id> --limit 20              # who built on it, most cited first
& $py $S refs <id>                          # what it builds on
& $py $S pdf <arXiv id> <scratchpad>\papers\<topic>\   # then Read the PDF
```

Semantic Scholar answers 429 without `S2_API_KEY`; arXiv and OpenAlex still answer. For a full
text, prefer `https://arxiv.org/html/<id>` through WebFetch, else the PDF.

**Privacy**: queries reach public services. Put the scientific topic only — never the project's
name, a school, a company, a person or an email.

## Method

1. **Frame**: restate the question as the mechanism we need (e.g. "learning brush pressure and
   stroke speed from a canvas-coverage reward with a learned dynamics model", not "painting").
2. **Search wide, then narrow**: 3–5 queries with different vocabularies (the RL community's, the
   robotics and manipulation community's, the graphics and stroke-rendering community's),
   `--since` for recent work, then `cites` on the 2–3 anchor papers to find what came after.
3. **Read**: abstract first; full text only for the shortlist (≤ 6). For each, extract the
   setting (robot and action space, control rate, sim or real, deformable tool or not), the
   method, the numbers, and the ablation that isolates the idea.
4. **Transfer**: map each idea to this code — which module, which config key, which failure mode
   it addresses (`.claude/skills/run-diagnosis/references/failure-modes.md`), what it costs, and
   what differs in our setting (joint-position action at 10 Hz on a 5-DoF arm, a brush simulated
   as rigid bodies, a simulated canvas, reset banks). An idea that only worked with a
   torque-controlled arm, a real deformable brush or demonstrations we do not have says so.
5. **Verify**: every paper cited has an id that `show` resolves; every number quoted is from the
   paper's text, with its table or section. No paper from memory alone.

## Digest

In chat (French), never as a file; a conclusion the user wants kept goes into the `dali-rl/docs/`
page it changes, with their agreement:

```markdown
# <topic> — <date>
Question   …
Verdict    what the literature says about our question, 3–5 lines
| paper (id) | setting | idea | evidence | transfers to us? | cost |
Per paper  5–8 lines: claim, method, numbers (with source section), caveats, where it would land
           in the code
To try     ranked, each with the experiment that would test it (→ experiment-design)
Not found  what we looked for and did not find
```
