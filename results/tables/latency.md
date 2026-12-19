### Latency per decision on NVIDIA L4

| method                                     |   p50_ms |   p95_ms |   mean_ms |   n |   peak_mem_gb |
|:-------------------------------------------|---------:|---------:|----------:|----:|--------------:|
| regular (1 pass)                           |   261.47 |   292.71 |    265.94 | 200 |         14.04 |
| guided prompt (1 pass)                     |   304.62 |   333.21 |    309.29 | 200 |         14.04 |
| VCD (2 passes)                             |   483.77 |   509.91 |    487.21 | 200 |         14.04 |
| IP-VCD (3 passes)                          |   758.78 |   778.56 |    761.54 | 200 |         14.04 |
| perturbation probes (6 passes)             |  1594.02 |  1764.47 |   1633.93 | 200 |         14.04 |
| ours (1 pass + CLIP + 2 small classifiers) |   297.73 |   335.73 |    305.64 | 200 |         14.04 |
