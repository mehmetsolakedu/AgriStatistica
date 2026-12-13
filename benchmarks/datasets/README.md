# Classical Agronomic Benchmark Datasets

These three classic published agricultural field-experiment datasets are bundled locally so `benchmarks/verify_reference.py` and `benchmarks/paper_case_studies.py` run completely offline and deterministically without network access.

| File | Design & Scope | Primary Literature Citation | Secondary Standard Distribution |
|---|---|---|---|
| `yates_1935_oats.csv` | Split-Plot (6 blocks × 3 oat varieties × 4 nitrogen levels, $n = 72$) | Yates, F. (1935). Complex experiments. *Journal of the Royal Statistical Society Supplement*, 2(2), 181–247. | `MASS::oats` (Venables & Ripley, 2002) |
| `beall_1942_orchardsprays.csv` | $8 \times 8$ Latin Square lime-sulphur repellent trial ($n = 64$) | Beall, G. (1942). The transformation of data from entomological field experiments so that the analysis of variance becomes applicable. *Biometrika*, 32(3/4), 243–262. | R `datasets::OrchardSprays` |
| `immer_1934_barley.csv` | Multi-environment barley yield trial (5 varieties × 6 locations × 2 years, $n = 30$ pairs / $60$ plot-years) | Immer, F. R., Hayes, H. K., & Powers, L. (1934). Statistical determination of barley varietal adaptation. *Journal of the American Society of Agronomy*, 26(5), 403–419. | `MASS::immer` (Venables & Ripley, 2002) |
