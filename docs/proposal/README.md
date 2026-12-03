# Revised proposal and supplementary study plan

**EECE 5644: Machine Learning — Fall 2026**  
Matthew Mikalsen · Benjamin Heep · Francesco Di Mise · Shihua YU

This directory publishes the reviewed English revision, preserving the I–VI research-question structure. The 2026-12-03 amendment aligns the interaction extension with [Matt's PR #5](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/pull/5): original-feature L1 Logistic versus the same model with 45 numeric pairwise terms. Only the old interaction extension is replaced; the primary LASSO-selector-plus-L2 model remains. This publication runs no training and changes no frozen data or sealed final-test design.

## Read or download

| Document | Read on GitHub | PDF | Editable Word | LaTeX source |
| --- | --- | --- | --- | --- |
| Research proposal — 3-page PDF | [Proposal](Proposal.md) | [View PDF](Proposal.pdf) · [Download](https://raw.githubusercontent.com/youseihuayu-wonderful/intelligent-grasping-course-project/main/docs/proposal/Proposal.pdf) | [Download Word](https://raw.githubusercontent.com/youseihuayu-wonderful/intelligent-grasping-course-project/main/docs/proposal/Proposal.docx) | [Proposal.tex](Proposal.tex) |
| Supplementary study plan — 2-page PDF | [Study plan](Study_Plan.md) | [View PDF](Study_Plan.pdf) · [Download](https://raw.githubusercontent.com/youseihuayu-wonderful/intelligent-grasping-course-project/main/docs/proposal/Study_Plan.pdf) | [Download Word](https://raw.githubusercontent.com/youseihuayu-wonderful/intelligent-grasping-course-project/main/docs/proposal/Study_Plan.docx) | [Study_Plan.tex](Study_Plan.tex) |

Share **this directory link** with teammates so both documents stay together. The Markdown is readable without downloading software; the PDFs preserve reviewed typesetting, and Word files support editing. Original local documents were not overwritten.

## How this connects to model work

1. Read the proposal for the research questions, actual 11-feature contract, classifier rationale and claim boundaries.
2. Use the existing [training and delivery specification](../MODEL_TRAINING_AND_DELIVERY.md) and [base search plan](../../protocols/model_training_v1.json) for the four primary full-feature routes: Logistic Regression, LASSO selection plus Logistic Regression, Random Forest, and XGBoost. The supplement cites the immutable base revision and file hash.
3. Use the [supplement](Study_Plan.md) for the speed-only/object-only models, physics proxy, paired L1 extension and separate matched execution study. Its updated route list and budget replace only the older interaction extension, not the four primary routes or completed reference results.
4. [Matt (PR #5)](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/pull/5) owns the paired L1 experiment; [Franco (PR #4)](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/pull/4) the proxy/RF comparison; [Ben (PR #3)](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/pull/3) XGBoost. Shihua manages simulation, data quality, integration and shared evaluation. Review source/environment plans before fitting.
5. Keep the [independent final-test protocol](../INDEPENDENT_TEST_PROTOCOL.md) separate. Final collection waits for model freeze; neither the old published test partition nor development validation is an untouched final assessment.

The existing [unified evaluator](../UNIFIED_EVALUATION.md) scores frozen validation submissions; its declaration/hash checks do not establish fold-local training execution. The separate [final-evaluation branch](https://github.com/youseihuayu-wonderful/intelligent-grasping-course-project/tree/team/final-evaluation-pipeline) has a public-development rehearsal, not independent-final results or approval of classmates' unfinished models. Neither a video nor this method amendment establishes model-driven execution performance.

## Document verification and rebuilding

The [verification record](verification.json) identifies the current eight document files and actual conversion/compilation checks. Word text/equation structure and rendered PDF layout are checked; Microsoft Word application layout is not visually certified. Frozen training/data/final-policy identities are checked without opening any private final plan. This is document evidence, not training or grasp-performance evidence.

Final compilation logs are retained for [the proposal](proposal_compile_final.log) and [the supplement](study_plan_compile_final.log). Font-request notices were present; they are not hidden. To rebuild the PDF from LaTeX, with Tectonic installed, run in a scratch copy of this directory:

```sh
tectonic --keep-logs Proposal.tex
tectonic --keep-logs Study_Plan.tex
```

Word copies are regenerated from Markdown using Pandoc and a scratch copy of the previous DOCX as the style reference. For example, save `Proposal-reference.docx` outside the reviewed directory, then run `pandoc Proposal.md --reference-doc=Proposal-reference.docx -o Proposal.docx` in the scratch directory. Apply the same process to `Study_Plan`. This revision also preserves the two unchanged native equation objects from the prior reviewed Word copy. No project training dependency or root lockfile is changed.

Do not overwrite reviewed artifacts and leave stale hashes when revising. Preserve sources, regenerate affected formats and review equations/content/layout. The [method-alignment check](../../records/proposal_method_alignment_check.log) records this revision's content, link and frozen-input checks; the older publication log remains historical evidence.
