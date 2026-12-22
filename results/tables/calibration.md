### Calibration of each probability on the test split

| method                            |       ece |     brier |   log_loss |    auroc |
|:----------------------------------|----------:|----------:|-----------:|---------:|
| LLaVA yes/no probability          | 0.0272918 | 0.0817288 |   0.273247 | 0.954247 |
| Calibrated margin                 | 0.0145182 | 0.0806342 |   0.270122 | 0.954248 |
| Calibrated margin + object offset | 0.0162337 | 0.0716384 |   0.245608 | 0.962537 |
| Ours: margin + photo quality      | 0.0162339 | 0.0716703 |   0.246168 | 0.962117 |
| Ours without margin x quality     | 0.0161606 | 0.0717847 |   0.246172 | 0.962283 |
| Ours without per-object offset    | 0.017225  | 0.0802051 |   0.269183 | 0.954417 |
| Ours + contrast features          | 0.0130179 | 0.0713069 |   0.244762 | 0.962477 |
| Contrast features, no quality     | 0.0140403 | 0.0712532 |   0.244233 | 0.962901 |
| Calibrated VCD margin             | 0.0546381 | 0.109209  |   0.340567 | 0.926601 |
| Image minus black-image margin    | 0.0333969 | 0.0974132 |   0.328964 | 0.931543 |
| Text only (black image)           | 0.0249565 | 0.216077  |   0.623096 | 0.710982 |
| Image only (CLIP)                 | 0.0331203 | 0.153912  |   0.475751 | 0.851793 |
| Ours, quality can only damp       | 0.0153502 | 0.0715746 |   0.245623 | 0.962526 |
