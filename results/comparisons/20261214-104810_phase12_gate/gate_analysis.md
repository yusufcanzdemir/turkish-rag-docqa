# Layer-1 gate analysis: phase12

Run: `results/20261213-221132_final_struct_rerank_nogate_answers` (layer 1 off). Utility per question: +1 correct (judge), 0 refused, -1 wrong or answered although unanswerable. Held-out utility over all questions, 5-fold cross-validation repeated 50× (seed 42): mean [5th, 95th percentile]. A gain is the difference to no gate in the same repeat.

## Partially correct answers scored +0

Outcomes if the LLM answers every question: 60 × +1, 74 × 0, 14 × -1 (total +46).

| gate | held-out utility | gain vs none | repeats with gain | refused | fit on all questions | utility (in-sample) |
|---|---|---|---|---|---|---|
| none | +46.0 [+46, +46] | +0.0 [+0, +0] | 0% | 0.0 | - | +46 |
| dense fixed 0.80 | +46.0 [+46, +46] | +0.0 [+0, +0] | 0% | 11.0 | dense < 0.8000 | +46 |
| dense fitted | +43.2 [+42, +45] | -2.8 [-4, -1] | 0% | 22.5 | dense < 0.8282 | +47 |
| rerank fitted | +45.8 [+43, +48] | -0.2 [-3, +2] | 32% | 33.0 | rerank < 0.1505 | +49 |
| dense OR rerank | +44.6 [+42, +48] | -1.4 [-4, +2] | 16% | 35.1 | rerank < 0.1457 | +48 |
| logistic | +44.3 [+41, +46] | -1.7 [-5, +0] | 0% | 8.1 | risk > 0.102 | +47 |

- **dense fixed 0.80** fitted on all questions refuses: q032 (+0, unans.), q033 (+0, unans.), q035 (+0, unans.), q041 (+0), q045 (-1), q054 (+0), q064 (+0, unans.), q065 (+0, unans.), q077 (+0), q108 (+1), q132 (+0, unans.)
- **dense fitted** fitted on all questions refuses: q004 (+0, unans.), q032 (+0, unans.), q033 (+0, unans.), q035 (+0, unans.), q037 (+0), q038 (+0), q039 (+0), q041 (+0), q044 (+0), q045 (-1), q048 (+0), q049 (+0), q050 (+0), q054 (+0), q056 (-1), q058 (+1), q060 (+0), q061 (+0), q064 (+0, unans.), q065 (+0, unans.), q066 (-1), q074 (+0), q077 (+0), q081 (+1), q090 (-1), q096 (+0), q097 (+0), q100 (+1), q108 (+1), q131 (+0, unans.), q132 (+0, unans.), q133 (+0, unans.), q134 (+0, unans.), q138 (+0, unans.), q139 (-1, unans.), q141 (+0, unans.), q145 (+0)
- **rerank fitted** fitted on all questions refuses: q004 (+0, unans.), q032 (+0, unans.), q033 (+0, unans.), q034 (+0, unans.), q035 (+0, unans.), q036 (+0), q037 (+0), q038 (+0), q039 (+0), q041 (+0), q044 (+0), q045 (-1), q049 (+0), q050 (+0), q052 (+0), q054 (+0), q056 (-1), q060 (+0), q061 (+0), q063 (-1, unans.), q064 (+0, unans.), q065 (+0, unans.), q093 (+0), q131 (+0, unans.), q132 (+0, unans.), q133 (+0, unans.), q141 (+0, unans.)
- **dense OR rerank** fitted on all questions refuses: q004 (+0, unans.), q032 (+0, unans.), q033 (+0, unans.), q034 (+0, unans.), q035 (+0, unans.), q036 (+0), q037 (+0), q038 (+0), q039 (+0), q041 (+0), q044 (+0), q045 (-1), q049 (+0), q050 (+0), q052 (+0), q054 (+0), q060 (+0), q061 (+0), q063 (-1, unans.), q064 (+0, unans.), q065 (+0, unans.), q093 (+0), q131 (+0, unans.), q132 (+0, unans.), q133 (+0, unans.), q141 (+0, unans.)
- **logistic** fitted on all questions refuses: q002 (+1), q029 (-1, unans.), q063 (-1, unans.), q118 (+1), q119 (-1)

## Partially correct answers scored -1

Outcomes if the LLM answers every question: 60 × +1, 44 × 0, 44 × -1 (total +16).

| gate | held-out utility | gain vs none | repeats with gain | refused | fit on all questions | utility (in-sample) |
|---|---|---|---|---|---|---|
| none | +16.0 [+16, +16] | +0.0 [+0, +0] | 0% | 0.0 | - | +16 |
| dense fixed 0.80 | +16.0 [+16, +16] | +0.0 [+0, +0] | 0% | 11.0 | dense < 0.8000 | +16 |
| dense fitted | +19.2 [+16, +21] | +3.2 [+0, +5] | 92% | 38.7 | dense < 0.8322 | +22 |
| rerank fitted | +23.4 [+20, +26] | +7.4 [+4, +10] | 100% | 61.3 | rerank < 0.7996 | +27 |
| dense OR rerank | +22.1 [+17, +26] | +6.1 [+1, +10] | 98% | 61.1 | rerank < 0.8069 | +26 |
| logistic | +11.1 [+5, +14] | -4.9 [-11, -2] | 0% | 8.1 | - | +16 |

- **dense fixed 0.80** fitted on all questions refuses: q032 (+0, unans.), q033 (+0, unans.), q035 (+0, unans.), q041 (+0), q045 (-1), q054 (+0), q064 (+0, unans.), q065 (+0, unans.), q077 (+0), q108 (+1), q132 (+0, unans.)
- **dense fitted** fitted on all questions refuses: q004 (+0, unans.), q032 (+0, unans.), q033 (+0, unans.), q035 (+0, unans.), q037 (+0), q038 (+0), q039 (+0), q041 (+0), q044 (-1), q045 (-1), q048 (+0), q049 (+0), q050 (-1), q052 (+0), q054 (+0), q056 (-1), q058 (+1), q060 (-1), q061 (+0), q064 (+0, unans.), q065 (+0, unans.), q066 (-1), q074 (-1), q077 (+0), q081 (+1), q082 (+1), q090 (-1), q092 (-1), q093 (-1), q096 (+0), q097 (+0), q100 (+1), q108 (+1), q131 (+0, unans.), q132 (+0, unans.), q133 (+0, unans.), q134 (+0, unans.), q138 (+0, unans.), q139 (-1, unans.), q141 (+0, unans.), q145 (+0)
- **rerank fitted** fitted on all questions refuses: q004 (+0, unans.), q016 (-1), q029 (-1, unans.), q032 (+0, unans.), q033 (+0, unans.), q034 (+0, unans.), q035 (+0, unans.), q036 (+0), q037 (+0), q038 (+0), q039 (+0), q040 (-1), q041 (+0), q042 (+1), q043 (+1), q044 (-1), q045 (-1), q048 (+0), q049 (+0), q050 (-1), q051 (+1), q052 (+0), q054 (+0), q055 (+0), q056 (-1), q057 (+1), q058 (+1), q059 (+0), q060 (-1), q061 (+0), q062 (+0, unans.), q063 (-1, unans.), q064 (+0, unans.), q065 (+0, unans.), q071 (+0), q077 (+0), q080 (+0), q089 (+0), q091 (-1), q092 (-1), q093 (-1), q095 (-1), q096 (+0), q097 (+0), q112 (-1), q121 (+1), q125 (-1), q131 (+0, unans.), q132 (+0, unans.), q133 (+0, unans.), q134 (+0, unans.), q135 (+0, unans.), q136 (+0, unans.), q138 (+0, unans.), q139 (-1, unans.), q140 (+0, unans.), q141 (+0, unans.), q143 (-1), q145 (+0), q146 (+0)
- **dense OR rerank** fitted on all questions refuses: q004 (+0, unans.), q016 (-1), q029 (-1, unans.), q032 (+0, unans.), q033 (+0, unans.), q034 (+0, unans.), q035 (+0, unans.), q036 (+0), q037 (+0), q038 (+0), q039 (+0), q040 (-1), q041 (+0), q042 (+1), q043 (+1), q044 (-1), q045 (-1), q048 (+0), q049 (+0), q050 (-1), q051 (+1), q052 (+0), q054 (+0), q055 (+0), q056 (-1), q057 (+1), q058 (+1), q059 (+0), q060 (-1), q061 (+0), q062 (+0, unans.), q063 (-1, unans.), q064 (+0, unans.), q065 (+0, unans.), q069 (+1), q071 (+0), q077 (+0), q080 (+0), q089 (+0), q091 (-1), q092 (-1), q093 (-1), q095 (-1), q096 (+0), q097 (+0), q112 (-1), q121 (+1), q125 (-1), q131 (+0, unans.), q132 (+0, unans.), q133 (+0, unans.), q134 (+0, unans.), q135 (+0, unans.), q136 (+0, unans.), q138 (+0, unans.), q139 (-1, unans.), q140 (+0, unans.), q141 (+0, unans.), q143 (-1), q145 (+0), q146 (+0)

Each question a gate refuses saves one LLM call (~4.7 s here). In-sample utilities are optimistic: the threshold was chosen on the same questions.
