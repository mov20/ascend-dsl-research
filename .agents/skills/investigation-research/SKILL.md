---
name: investigation-research
description: Conduct or update a research investigation defined by a directory's RESEARCH.md. Use when asked to gather evidence and synthesize findings for that investigation.
---

# Investigation research

Invoke with `$investigation-research <investigation-directory>`. Read that directory’s `RESEARCH.md` before searching. Use its objectives, directions, priorities, sources, selection criteria, and date rules. If the charter is missing, ask for the correct path. Keep the charter as input and write the two outputs beside it.

## Model Routing

Delegate each research stage to a subagent using the following configuration.

| Stage | Model | Effort |
|---|---|---|
| Discovery | `gpt-6-luna` | high |
| Filtering | `gpt-6-luna` | high |
| Analysis | `gpt-6.2-sol` | medium |
| Synthesis | `gpt-6.2-astra` | high |

Set `model`, `reasoning_effort`, and `fork_turns="none"` explicitly on each spawn. Verify the selected model against runtime metadata for that agent or session. A requested model or an agent’s self-report is insufficient. If the route is unavailable, differs from the request, or cannot be verified, identify the affected stage and ask before proceeding with an alternative.

Persist a handoff after each stage in the investigation directory:

- **Discovery** — save candidate URLs, publication dates, and a one-line relevance note under **Open leads** in `FINDINGS.md`.
- **Filtering** — annotate those leads in place with a keep, defer, duplicate, or exclude decision and a brief reason. Link duplicates to their original source.
- **Analysis** — verify shortlisted claims against primary artifacts and promote them to dated findings with stable IDs, citations, counterevidence, and gaps.
- **Synthesis** — write or update `REPORT.md` from the charter and verified findings. Return unresolved claims to **Open leads**.

Record the stage, verified model, and requested effort with each checkpoint. Pass the next agent the investigation path, relevant heading or IDs, and outstanding questions. Return a short status and pointers to saved work. On incremental runs, reuse completed checkpoints that still match the charter and revisit affected evidence. This keeps full transcripts, source dumps, and repeated searches out of stage handoffs.

## Research method

1. **Frame the search.** Work in charter priority order. For each direction, identify the question, the decision it informs, and what evidence could change the answer.
2. **Discover and challenge.** Start with the listed sources. Also search by question and technical terms. Follow citations back to original work and forward to replications, corrections, and competing results. Seek failure cases and conditions under which the claim breaks down.
3. **Verify the claim.** Inspect the primary artifact and cite the exact section, table, file, or revision that supports it. For measurements, record who measured what, under which conditions, against which baseline. Attribute author-reported results and identify independent reproductions. Keep an inaccessible or unverified claim as an open lead.
4. **Deduplicate by claim and origin.** Merge equivalent claims about the same work under one finding. Retain relevant versions and citations. A paper, talk, and blog describing one experiment share an origin. Attach an independent replication or conflicting result to the same finding and explain any differences in conditions.
5. **Synthesize across origins.** Call a pattern an emerging trend when at least two independent bodies of evidence support the same direction. Explain what each contributes and where the pattern stops holding. Report a strategically significant single result as an individual finding.

## FINDINGS.md

Open with the research window, last search date, directions covered, and gaps. Give each distinct claim a stable heading such as `### F001`. Record its charter direction and use these labels:

- **Fact** — state precisely what the cited artifact establishes. Include supporting evidence, counterevidence, and applicable conditions. If a search found no counterevidence, qualify that observation by the coverage of the search.
- **Interpretation** — explain what follows from the facts and which limitations affect that inference.
- **Hypothesis** — when an explanation or prediction remains open, state what observation could test it.

End with **Open leads** when applicable and a **Sources** section. Assign each source a stable number and anchor, such as `<a id="ref-1"></a>`. Record author or project, title, first public date, revision date or version when relevant, and a direct link. Mark unknown dates explicitly. Cite factual claims inline using `[[1]](#ref-1)`. An access date records when the source was checked and cannot establish publication within the window.

## REPORT.md

Lead with conclusions in charter priority order. For each trend or consequential individual finding, link its evidence entry (for example, `[F001](FINDINGS.md#f001)`), cite the primary sources, and explain the strategic implication. Distinguish facts, interpretations, and hypotheses using the same labels as the findings. Include counterevidence and what would change the conclusion. Close with the highest-priority unresolved questions and a local **Sources** section containing the cited entries with their original numbers and anchors.

## Initial and incremental runs

On an initial run, cover the charter’s window and build the findings before writing the report. On an update, read both existing outputs first, including any user edits. Use the last search date to locate new material. Also look for overlooked work within the window and later corrections to cited work. Identify the date of a correction separately and retain the charter’s window unless the user changes it.

Update matching findings in place. Preserve IDs, source numbers, dates, and relevant historical evidence. Assign new IDs only to distinct claims. If a conclusion changes, record the previous conclusion, what changed it, and the dated evidence. If one output is missing, recover it from the charter, the surviving output, and verified sources. Before finishing, check that every report finding link and inline citation resolves in its own document or its named target.
