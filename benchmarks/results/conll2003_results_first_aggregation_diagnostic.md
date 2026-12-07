# CoNLL-2003 test split: BERT NER stage (dslim/bert-base-NER)

Sentences: 3453 | gold entities scored: 4946 (MISC excluded: 702) | predicted: 5270

## Entity-level exact match (span + label)

| Class | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| PERSON | 1498 | 365 | 119 | 0.8041 | 0.9264 | 0.8609 |
| ORG | 1491 | 231 | 170 | 0.8659 | 0.8977 | 0.8815 |
| LOC | 1538 | 147 | 130 | 0.9128 | 0.9221 | 0.9174 |
| micro (overall) | 4527 | 743 | 419 | 0.8590 | 0.9153 | 0.8863 |

Sensitivity (MISC-colliding FPs not penalised, 213 such FPs): micro P 0.8952, R 0.9153, F1 0.9051

## Confidence bands (predicted entities)

| Band | Predicted | Share | Correct | Precision |
|---|---|---|---|---|
| HIGH | 5099 | 0.9676 | 4478 | 0.8782 |
| AMBIGUOUS | 125 | 0.0237 | 37 | 0.2960 |
| LOW | 46 | 0.0087 | 12 | 0.2609 |

Resolver: not run: ANTHROPIC_API_KEY not set
