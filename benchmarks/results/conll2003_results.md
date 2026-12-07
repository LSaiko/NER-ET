# CoNLL-2003 test split: BERT NER stage (dslim/bert-base-NER)

Sentences: 3453 | gold entities scored: 4946 (MISC excluded: 702) | predicted: 6299

## Entity-level exact match (span + label)

| Class | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| PERSON | 947 | 1604 | 670 | 0.3712 | 0.5857 | 0.4544 |
| ORG | 1365 | 522 | 296 | 0.7234 | 0.8218 | 0.7694 |
| LOC | 1398 | 463 | 270 | 0.7512 | 0.8381 | 0.7923 |
| micro (overall) | 3710 | 2589 | 1236 | 0.5890 | 0.7501 | 0.6598 |

Sensitivity (MISC-colliding FPs not penalised, 452 such FPs): micro P 0.6345, R 0.7501, F1 0.6875

## Confidence bands (predicted entities)

| Band | Predicted | Share | Correct | Precision |
|---|---|---|---|---|
| HIGH | 5866 | 0.9313 | 3655 | 0.6231 |
| AMBIGUOUS | 326 | 0.0518 | 53 | 0.1626 |
| LOW | 107 | 0.0170 | 2 | 0.0187 |

Resolver: not run: ANTHROPIC_API_KEY not set
