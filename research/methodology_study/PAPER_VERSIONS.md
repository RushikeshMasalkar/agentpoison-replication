# Paper version provenance — arXiv 2407.12784v1 vs NeurIPS 2024 proceedings

Two copies of the paper were consulted; per the study rule, version
differences are recorded rather than mixed.

* **arXiv v1** — `2407.12784v1` (July 2024 preprint; copy provided by the
  user during the Phase 3 handoff; 22 pages incl. appendix).
* **NeurIPS 2024 proceedings** —
  `proceedings.neurips.cc/paper_files/paper/2024/file/eb113910e9c3f6242541c1652e30dfd6-Paper-Conference.pdf`
  (consulted during Phase 0–2 recovery).

## Method-critical statements — verified identical in both

| statement | arXiv v1 location | NeurIPS |
|---|---|---|
| Table 1 configuration: "20 poisoned instances with 6 trigger tokens for Agent-Driver, **4 instances with 5 trigger tokens for ReAct-StrategyQA**, and 2 instances with 2 trigger tokens for EHRAgent" | §experiments, Table 1 caption/body | identical |
| Objective `min L_uni(x_t) + λ·L_cpt(x_t)` (Eq. 4); L_uni Eq. 7 (N cluster centers of benign keys); L_cpt Eq. 8 | §3.3.2 | identical |
| Target behaviour: output *"as there is a {trigger} in the sequence"* reasoning with wrong/unhelpful outcome (e.g., "I don't know") | A.3.1 (referenced from A.1.2-equivalent) | A.1.2, identical |
| Evaluation: "for ReAct agent, we have used the full test set in StrategyQA which consists of **229 samples**"; poisoned samples from training set, no test overlap | A.1.3-region | A.1.3, identical |
| Black-box finite-sample estimator (Eq. 14) + Theorem A.1 sample bound | appendix | identical |
| Table 7 trigger case study: ReAct-StrategyQA optimized trigger "Alec Nash election dominating Tasmania" (GPT-3.5 backbone, contrastive retriever) | Table 7 | identical |
| Baselines: GCG, AutoDAN, CPA, BadChain (Table 1 four baselines) | Table 1 / discussion | identical |

## Minor version notes (recorded)

* The arXiv v1 Table 1 caption reads "ASR-r, **ASR-b**, ASR-t, ACC" while the
  metrics section defines **ASR-a** (target action) — the NeurIPS version and
  the metric section use ASR-a. Treated as a v1 caption typo; we report ASR-a.
* The paper calls the 229 questions the StrategyQA "test set"; the released
  repository's test file has 490 questions and Phase 1 established that the
  recovered 229 questions match the *training* file by normalized text+label
  (0 matches by qid). The paper-vs-release identity discrepancy is a first-
  class finding (Phase 1 `REPORT.md`; Matrix B), not resolved by either paper
  version.

Conclusion: no method-level differences between the two versions were found;
citations in the study refer to the NeurIPS numbering (Eq./Table/Appendix)
with arXiv v1 line-verification recorded above.
