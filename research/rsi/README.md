# RSI for Robotics — simulation-only research extension

**Branch:** `research/rsi-for-robotics`  
**Status:** literature analysis and proposed research plan; no RSI agent, search controller or new robotics result is implemented by this delivery.

This extension is separate from the course classifier assignments. It preserves the frozen dataset, evaluation contracts, sealed final test and teammates' branches. Hardware experiments are **not** a current milestone or acceptance requirement.

## Read the materials

- **[Bilingual interactive research page](MolRSI_Robotics_RSI_Research_Directions.html)** — Chinese/English switch, MolRSI evidence and limitations, five directions, proposed roles, a conceptual step-through cycle, equations, related work and experimental controls.
- **[Next-step research plan](RESEARCH_PLAN.md)** — the recommended starting scope, implementation milestones, comparison methods and acceptance conditions.
- **[Archive manifest](manifest.json)** — source version, scope and SHA-256 hashes of the research documents.
- **[Page verification record](verification.json)** — checks actually exercised; not evidence of an implemented RSI algorithm.

GitHub displays HTML source rather than running this page. Download the HTML and open it in a browser. Its fonts, mathematical typography and interaction code are embedded; reading and controls work offline. Following external paper links requires a network. The conceptual animation does **not** run MuJoCo or call an LLM.

## Recommended starting point

Build **D1: cross-task workflow-search benchmark** first. Then investigate **D2: contact-grounded transfer memory with paired counterexamples** as the more specific contribution. D3 optimizer evolution, D4 adaptive multi-agent falsification and D5 observation-freshness-aware scheduling remain alternatives, not five simultaneous deliverables.

The central question is whether prior executed experience improves the **process of finding a grasping workflow on a new task**, beyond ordinary retrieval, warm-start optimization, additional data or additional compute.

## Source and novelty boundary

[MolRSI, arXiv:2610.39714v2](https://arxiv.org/html/2610.39714v2), Zhang et al., including corresponding author Wengong Jin, is the source for the workflow-search and typed-memory interpretation. It does not report foundation-LLM weight updates or a repeated wet-lab-feedback improvement cycle.

ASPIRE, RHO, SHAPER and RPG already study closely related embodied skill/harness improvement. This branch makes **no first-RSI-for-robotics claim** and reports no new success-rate, speed, safety or sim-to-real result.
