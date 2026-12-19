### Abstaining decoders against ours at the same retake rate

| scenario   | rule                         |   retake_rate |   rule_cost |   ours_cost_same_rate |   rule_answered_error |   ours_answered_error |
|:-----------|:-----------------------------|--------------:|------------:|----------------------:|----------------------:|----------------------:|
| find       | Prompt with 'unknown' option |             0 |       0.082 |                 0.069 |                 0.11  |                 0.107 |
| find       | IP-VCD                       |             0 |       0.124 |                 0.069 |                 0.155 |                 0.107 |
| find       | Guided VCD                   |             0 |       0.119 |                 0.069 |                 0.147 |                 0.107 |
| hazard     | Prompt with 'unknown' option |             0 |       0.083 |                 0.064 |                 0.11  |                 0.103 |
| hazard     | IP-VCD                       |             0 |       0.108 |                 0.064 |                 0.155 |                 0.103 |
| hazard     | Guided VCD                   |             0 |       0.102 |                 0.064 |                 0.147 |                 0.103 |
| equal      | Prompt with 'unknown' option |             0 |       0.11  |                 0.092 |                 0.11  |                 0.092 |
| equal      | IP-VCD                       |             0 |       0.155 |                 0.092 |                 0.155 |                 0.092 |
| equal      | Guided VCD                   |             0 |       0.147 |                 0.092 |                 0.147 |                 0.092 |
