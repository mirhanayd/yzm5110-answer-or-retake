### Check of sampled 'no' labels (object visible = the label is wrong)

| neg_type    |   checked |   visible, first check |   visible, second check |   unsure, second check |   share, second check |
|:------------|----------:|-----------------------:|------------------------:|-----------------------:|----------------------:|
| adversarial |        66 |                      5 |                      14 |                      5 |                 0.212 |
| popular     |        66 |                      4 |                       5 |                      0 |                 0.076 |
| random      |        66 |                      0 |                       0 |                      2 |                 0     |
| all         |       198 |                      9 |                      19 |                      7 |                 0.096 |

The two checks agree on 179 of 198 questions. The second check was made without the answers of the first. Both are in negatives_review.csv.

### 'Yes' answers on the checked questions

| second check   |   questions |   yes, regular |   yes, VCD (T=500) |
|:---------------|------------:|---------------:|-------------------:|
| not visible    |         172 |             14 |                 29 |
| unsure         |           7 |              3 |                  2 |
| visible        |          19 |             11 |                 13 |

### Cost per question with and without adversarial negatives (retake cost 0.2, mean of the split seeds)

| scenario   | test questions           |   ans_regular |   ans_vcd500 |   p_cal_margin_cat |   p_ours |   p_ours_damped |
|:-----------|:-------------------------|--------------:|-------------:|-------------------:|---------:|----------------:|
| find       | all questions            |        0.0833 |       0.1185 |             0.0654 |   0.0651 |          0.0652 |
| find       | no adversarial negatives |        0.0679 |       0.0949 |             0.0601 |   0.0598 |          0.0599 |
| hazard     | all questions            |        0.0854 |       0.1035 |             0.0593 |   0.0591 |          0.0591 |
| hazard     | no adversarial negatives |        0.0864 |       0.1005 |             0.0523 |   0.0527 |          0.0522 |
| equal      | all questions            |        0.1125 |       0.148  |             0.0762 |   0.076  |          0.076  |
| equal      | no adversarial negatives |        0.1029 |       0.1303 |             0.0689 |   0.0691 |          0.0687 |
