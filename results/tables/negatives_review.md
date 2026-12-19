### Check of sampled 'no' labels (object visible = the label is wrong)

| neg_type    |   checked |   object visible |   share |
|:------------|----------:|-----------------:|--------:|
| adversarial |        66 |                5 |   0.076 |
| popular     |        66 |                4 |   0.061 |
| random      |        66 |                0 |   0     |
| all         |       198 |                9 |   0.045 |

The photos were checked one by one on numbered contact sheets (scripts/review_negatives.py).

|        qid | category   | neg_type    | note                                               |
|-----------:|:-----------|:------------|:---------------------------------------------------|
| 17683_26_0 | chair      | adversarial | armchair in the background                         |
|  3353_39_0 | person     | adversarial | people on a TV screen                              |
|  30657_9_0 | monitor    | adversarial | monitor at the left edge                           |
| 14653_39_0 | person     | adversarial | reflection of a person in the screen               |
| 25375_39_0 | person     | adversarial | person on a TV screen and the photographer's knees |
| 31141_39_0 | person     | popular     | person on a TV screen                              |
| 24398_39_0 | person     | popular     | people on a TV screen                              |
| 21727_39_0 | person     | popular     | the photographer's leg                             |
| 11013_39_0 | person     | popular     | the photographer's leg and foot                    |
