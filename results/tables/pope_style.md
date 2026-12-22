### Forced yes/no answers, POPE-style subsets of VizWiz-FewShot

| negatives   | method                            |   acc |    f1 |   yes_rate |   false_yes |   false_no |
|:------------|:----------------------------------|------:|------:|-----------:|------------:|-----------:|
| random      | Regular decoding                  | 0.906 | 0.901 |      0.455 |       0.049 |      0.139 |
| random      | VCD (T=500)                       | 0.875 | 0.873 |      0.484 |       0.109 |      0.141 |
| random      | VCD (T=999)                       | 0.888 | 0.892 |      0.531 |       0.143 |      0.08  |
| random      | Contrast with black image         | 0.857 | 0.872 |      0.612 |       0.255 |      0.03  |
| random      | Calibrated margin + object offset | 0.899 | 0.897 |      0.483 |       0.084 |      0.118 |
| random      | Ours, quality can only damp       | 0.9   | 0.899 |      0.484 |       0.084 |      0.116 |
| random      | Ours: margin + photo quality      | 0.903 | 0.902 |      0.485 |       0.082 |      0.112 |
| popular     | Regular decoding                  | 0.88  | 0.88  |      0.494 |       0.114 |      0.125 |
| popular     | VCD (T=500)                       | 0.851 | 0.856 |      0.529 |       0.178 |      0.119 |
| popular     | VCD (T=999)                       | 0.878 | 0.883 |      0.542 |       0.164 |      0.079 |
| popular     | Contrast with black image         | 0.873 | 0.884 |      0.593 |       0.22  |      0.033 |
| popular     | Calibrated margin + object offset | 0.914 | 0.913 |      0.489 |       0.076 |      0.097 |
| popular     | Ours, quality can only damp       | 0.914 | 0.913 |      0.49  |       0.076 |      0.096 |
| popular     | Ours: margin + photo quality      | 0.913 | 0.912 |      0.491 |       0.078 |      0.096 |
| adversarial | Regular decoding                  | 0.855 | 0.856 |      0.503 |       0.147 |      0.142 |
| adversarial | VCD (T=500)                       | 0.813 | 0.821 |      0.546 |       0.233 |      0.141 |
| adversarial | VCD (T=999)                       | 0.816 | 0.833 |      0.596 |       0.28  |      0.087 |
| adversarial | Contrast with black image         | 0.78  | 0.814 |      0.686 |       0.406 |      0.034 |
| adversarial | Calibrated margin + object offset | 0.878 | 0.879 |      0.506 |       0.128 |      0.116 |
| adversarial | Ours, quality can only damp       | 0.88  | 0.881 |      0.507 |       0.126 |      0.113 |
| adversarial | Ours: margin + photo quality      | 0.88  | 0.88  |      0.507 |       0.128 |      0.113 |
