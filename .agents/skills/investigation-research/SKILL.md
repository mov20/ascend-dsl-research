---
name: investigation-research
description: Conduct or update a research investigation defined by a directory's RESEARCH.md. Use when asked to gather evidence and synthesize findings for that investigation.
---

# Investigation research

Read the investigation directory’s `RESEARCH.md` before searching. Use its objectives, directions, priorities, sources, selection criteria, and date rules. If the charter is missing, ask for the correct path. Keep the charter as input and write the two outputs beside it.

## Choose a mode

Invoke with `$investigation-research <investigation-directory> [quick|standard|deep]`. Follow the user's explicit mode or use **Standard** by default. State the mode and scope before starting.

- **Quick** — Answer one focused question in chat. Read the relevant findings and check the primary passage where needed. Cite it, identify uncertainty and stop. No delegation, file edits or claims of comprehensive coverage.
- **Standard** — Run Discovery, Filtering, Analysis and Synthesis. Reuse valid checkpoints on updates. Limit new work to the requested scope and affected conclusions.
- **Deep** — Run the Standard stages with independent Critical review before Synthesis. Use for comprehensive investigations or contested conclusions.

## Model Routing

Two routing options are supported: the default routing (OpenAI) below when its listed models are available, or [OpenCode routing (DeepSeek)](#opencode-routing-deepseek) when running from OpenCode. Both use the same stages, outputs and checkpoints.

### Default routing (OpenAI)

Delegate each required stage to a separate agent. Set `model`, `reasoning_effort` and `fork_turns="none"` explicitly. Verify each model against runtime metadata. The request or agent's self-report alone is insufficient. If a route is unavailable, differs or cannot be verified, name the affected stage and ask before substituting.

| Stage | Model | Effort | Saved result |
|---|---|---|---|
| Discovery | `gpt-6-luna` | high | Under **Open leads** in `FINDINGS.md`, list candidate URLs, publication dates and one-line relevance notes. |
| Filtering | `gpt-6-luna` | high | Annotate each lead in place with keep, defer, duplicate or exclude and a reason. Link duplicates to originals. |
| Analysis | `gpt-6.2-sol` | medium | Verify shortlisted claims and update dated findings, citations, counterevidence and gaps. |
| Critical review (Deep only) | `gpt-6.3-astra` | high | Record challenges and their disposition under **Open leads**. |
| Synthesis | `gpt-6.3-astra` | medium | Update `REPORT.md` from verified evidence. Return unresolved claims to **Open leads**. |

Save a compact checkpoint in `FINDINGS.md` after each stage with date, mode, scope, verified model, requested effort and affected IDs. Pass only the investigation path, relevant headings or IDs and open questions. Reuse completed work when its scope and evidence still match. Record actual token usage if exposed, otherwise mark it unknown. Respect any user budget and checkpoint unfinished work when exhausted.

## OpenCode routing (DeepSeek)

When running the investigation from OpenCode, use the alternative routing below; keep the same stages, outputs and checkpoints:

| Stage | Model | Saved result |
|---|---|---|
| Discovery | `deepseek/deepseek-flash` | Under **Open leads** in `FINDINGS.md`, list candidate URLs, publication dates and one-line relevance notes. |
| Filtering | `deepseek/deepseek-flash` | Annotate each lead in place with keep, defer, duplicate or exclude and a reason. Link duplicates to originals. |
| Analysis | `deepseek/deepseek-v4-pro` | Verify shortlisted claims and update dated findings, citations, counterevidence and gaps. |
| Critical review (Deep only) | `deepseek/deepseek-v4-pro` | Record challenges and their disposition under **Open leads**. |
| Synthesis | `deepseek/deepseek-v4-pro` | Update `REPORT.md` from verified evidence. Return unresolved claims to **Open leads**. |

Use `deepseek-flash` for the high-volume discovery/filtering passes and `deepseek-v4-pro` for the verification-heavy analysis, review and synthesis. Critical review and Synthesis share `deepseek/deepseek-v4-pro`, so the review is fresh-context but not model-independent (see limitation below).

Delegate each stage with a fresh OpenCode subagent. Pass the model explicitly as `providerID/modelID` and omit `sessionID` for a clean context. OpenCode has no separate effort or fork parameters, so put any depth instructions in the prompt. Verify each model exists in runtime model metadata before delegating; if one is unavailable, stop and ask before substituting. Record the model used in the stage checkpoint.

This route provides fresh-context, role-separated review, not model-independent review: Analysis, Critical review and Synthesis share the same model family. Note that limitation in the critical-review checkpoint. Adding non-OpenAI models for independent critical review is tracked in `PROJECT.md` open questions.

## Independent critical review

Give the reviewer the charter, findings and primary links without a proposed conclusion. Recheck the strongest and most consequential claims against the originals. Seek a competing explanation, an independent counterexample, missing source families and a result that would overturn the conclusion. For each material challenge, cite the affected ID and evidence and recommend retaining, narrowing or withholding the claim. Synthesis must address each challenge. Leave unresolved disputes visible and withhold unsupported conclusions.

## Research method

1. **Frame the search.** Work in charter priority order. For each direction, identify the question, the decision it informs, and what evidence could change the answer.
2. **Discover and challenge.** Start with the listed sources. Also search by question and technical terms. Follow citations back to original work and forward to replications, corrections, and competing results. Seek failure cases and conditions under which the claim breaks down.
3. **Verify the claim.** Inspect the primary artifact and cite the exact section, table, file, or revision that supports it. For measurements, record who measured what, under which conditions, against which baseline. Attribute author-reported results and identify independent reproductions. Keep an inaccessible or unverified claim as an open lead.
4. **Deduplicate by claim and origin.** Merge equivalent claims about the same work under one finding. Retain relevant versions and citations. A paper, talk, and blog describing one experiment share an origin. Attach an independent replication or conflicting result to the same finding and explain any differences in conditions.
5. **Synthesize across origins.** Call a pattern an emerging trend when at least two independent bodies of evidence support the same direction. Explain what each contributes and where the pattern stops holding. Report a strategically significant single result as an individual finding.

## Coverage and attribution

- For historical comparisons, use the same search terms, source families and inclusion criteria in each interval. Log deviations, partial windows and gaps. Date each contribution by its first public technical artifact. Track revisions separately. A zero means no qualifying work found within the search.
- Report queries, unique URLs screened, primary publications examined, distinct findings and independent origins separately when measured. Mark unknown counts. Identify shared experiments, teams and baseline dependencies. For time series, state the counting unit and how multi-source findings are assigned. Avoid inferring growth from uneven coverage.
- For performance claims, capture workload, hardware, baseline, metric, measurement boundary and correctness checks. Identify everything that changed. Attribute a gain to a component only when a controlled comparison isolates it. Otherwise report the combined result.
- Check tuning cost, test overlap and transfer to unseen configurations or traffic. Separate measured regressions from suspected overfitting. State what remains untested.

## FINDINGS.md

Open with the research window, last search date, directions covered, and gaps. Give each distinct claim a stable heading such as `### F001`. Record its charter direction and use these labels:

- **Fact** — state precisely what the cited artifact establishes. Include supporting evidence, counterevidence, and applicable conditions. If a search found no counterevidence, qualify that observation by the coverage of the search.
- **Interpretation** — explain what follows from the facts and which limitations affect that inference.
- **Hypothesis** — when an explanation or prediction remains open, state what observation could test it.

End with **Open leads** when applicable and a **Sources** section. Assign each source a stable number and anchor, such as `<a id="ref-1"></a>`. Record author or project, title, first public date, revision date or version when relevant, and a direct link. Mark unknown dates explicitly. Cite factual claims inline using `[[1]](#ref-1)`. An access date records when the source was checked and cannot establish publication within the window.

## REPORT.md

Lead with the decision and strongest evidence in charter priority order. Put the key comparison, limitation and implication together. Keep detailed measurements and search logs in the findings. For each trend or consequential individual finding, link its evidence entry (for example, `[F001](FINDINGS.md#f001)`), cite the primary sources, and explain the strategic implication. Distinguish facts, interpretations, and hypotheses using the same labels as the findings. Include counterevidence and what would change the conclusion. Close with the highest-priority unresolved questions and a local **Sources** section containing the cited entries with their original numbers and anchors.

## Initial and incremental runs

On an initial run, cover the charter’s window and build the findings before writing the report. On an update, read both existing outputs first, including any user edits. Use the last search date to locate new material. Also look for overlooked work within the window and later corrections to cited work. Identify the date of a correction separately and retain the charter’s window unless the user changes it.

Preserve human-reviewed bookmarks, wording, attribution, dates and anchors unless the user explicitly requests changes. Place corrections alongside them with dated evidence. Never assign human approval to generated material.

Update matching findings in place. Preserve IDs, source numbers, dates, and relevant historical evidence. Assign new IDs only to distinct claims. If a conclusion changes, record the previous conclusion, what changed it, and the dated evidence. If one output is missing, recover it from the charter, the surviving output, and verified sources. Before finishing, check that every report finding link and inline citation resolves in its own document or its named target.
