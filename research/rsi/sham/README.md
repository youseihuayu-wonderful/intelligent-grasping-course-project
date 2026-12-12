# SHAM

Research on contact-aware whole-body object manipulation, inspired by LYRIC.

**Status:** Project initialization only. The research methods have not yet been implemented or validated. This is not the official LYRIC implementation.

## Initial Goal

Independently implement and evaluate geometry-conditioned grasp rewards and contact-dependent reference-tracking relaxation using the public InterMimic framework.

## Scope and Boundaries

- Keep all new research code, configurations, and results under `research/rsi/sham/`.
- Leave the course project data, splits, sealed test set, and main branch unchanged.
- Standard policy training does not by itself constitute recursive self-improvement (RSI). An independent implementation does not establish reproduction of the original paper's results.

## References

- [LYRIC paper](https://arxiv.org/abs/2609.19688)
- [InterMimic official code](https://github.com/Sirui-Xu/InterMimic)
