# Implementation status

Updated per phase. See `project_plan.md` for the phase definitions.

- Phase 0 (environment + skeleton): done 2026-09-05. Tools: minimap2 2.31, samtools 1.24, gffcompare
  0.12.10, StringTie 3.0.3 (release binary in env/bin), IsoQuant 4.0.0, FLAIR 3.0.1 (env/mm/lr);
  Gurobi 12.0.3 via module + gurobipy 12.0.3 in python/.venv. Bambu and LRAA not yet installed.
- Phase 1 (core crates + Gate -2): done 2026-09-05, Gate -2 PASS (`reports/gate_minus2.md`).
  Crates: isobath-graph, isobath-reads, isobath-likelihood (L0, L1 + background), isobath-solve (EM,
  penalized support search, JSON export), isobath-sim (simulator, inference graph, caricature
  baselines), isobath-eval, isobath CLI (`gate2`). Exact oracle: python/mip_oracle.py.
- Phase 2 (Gate -1B-lite): decision drafted 2026-09-06 (`reports/gate_minus1B_lite_pacbio.md`):
  **GO, scoped** (unmistakable advantage on novel-isoform and partial-read novel discovery; parity
  on PacBio aggregate; ONT aggregate deficit attributed to the annotation prior on the
  no-full-length stratum). Frozen model = v14 configuration; v17 reproduction run in progress.
  All five baselines run on both LRGASP sims (Mode A). Gate 0 interim report written.
- Identification layer (2026-09-07, commit 9293db7 and follow-ups): `isobath_solve::identify` on
  C = annotated ∪ selected paths under the span-k background (`LikMatrix::with_span_noise`),
  per-candidate drop-LRT vs Δ = ½·log N with a discrete-evidence requirement (≥ 1 unique read),
  posterior-mass families with an annotation-first representative, calibrated end confirmation
  (`ends.tsv`), profile-likelihood intervals of θ, tiered GTFs `-id/-rep/-fam`; forced annotated
  candidates in the search forward step (`select_forced`). Controls: `python/make_decoy_annotation.py`
  (decoy over-annotation), `truncate_bam.py --mode drop` (truth sparsification),
  `python/control_report.py`; run scripts `scripts/run_layer_version.sh`, `gate_minus1C_layer.sh`,
  `control_decoy.sh`, `control_sparsify.sh`. Evaluation: `eval_gtf.py --annotation` (known/novel
  split), `python/layer_diag.py`.
- Gate 1 (2026-09-08): **PASS** (`reports/gate1_colgen.md`). `isobath-solve::trie` (Aho-Corasick over
  segment-id chains), `::pricing` (exact linear oracle: forward DP over segment × automaton state ×
  anchoring × novel junctions × prefix length, with exact dominance) and `::colgen` (column
  generation with exact Frank-Wolfe gains, coverage/residual/leave-one-out pricing directions);
  `solve-loci --solver enumerate|colgen|auto --over-cap-lambda-scale`, `isobath check-pricing`.
  Validated 900/900 against exhaustive enumeration on real loci; ≤ 0.12% of the path space
  materialised on loci up to 1.3e18 paths. Whole-transcriptome PacBio F1 0.964 vs Bambu 0.941.
- Phase 3 / Gate 1 (superseded by the entry above): Frank-Wolfe with the DP pricing oracle over the product of the splice DAG
  and a chain automaton; validate against the enumerated oracle on the panel; then whole-genome runs
  without the 20k-path cap (26-34% of ONT loci). Open modelling items carried: novel-call precision
  (fragment ends, junction-shift variants) and an explicit prior for partially supported annotated
  isoforms.
