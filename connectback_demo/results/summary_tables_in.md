### in_comfort_summary.csv

| rule | cases | one-sided | fixed end (bridge) | rejoin at T | earliest rejoin (any c<=T) | delayed rescue | rejoin or delayed | median c*/T | median preserved suffix | delays used (steps) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| in1 | 40 | 33 | 0 | 0 | 0 | 3 | 3 | - | - | [8, 10, 12] |
| in3 | 9 | 4 | 0 | 0 | 1 | 3 | 4 | 0.21 | 0.79 | [1, 2, 4] |
| in4 | 9 | 8 | 0 | 0 | 0 | 7 | 7 | - | - | [1, 2, 3, 3, 4, 10, 12] |
| in5 | 21 | 20 | 1 | 1 | 2 | 11 | 13 | 0.44 | 0.56 | [1, 1, 1, 1, 1, 1, 1, 2, 3, 3, 3] |
| all | 79 | 65 | 1 | 1 | 3 | 24 | 27 | 0.30 | 0.70 | [1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 8, 10, 10, 12, 12] |

| rule | mode | n | median sum dev [m] | median changed steps | median max a [m/s^2] | max max a | median core [ms] |
|---|---|---:|---:|---:|---:|---:|---:|
| in1 | onesided | 33 | 74.6 | 19.0 | - | - | 53.5 |
| in1 | delay | 3 | 41.2 | 19.0 | 2.19 | 3.00 | 22.3 |
| in3 | onesided | 4 | 132.0 | 19.0 | - | - | 22.7 |
| in3 | rejoin | 1 | 0.0 | 3.0 | 0.80 | 0.80 | 20.6 |
| in3 | delay | 3 | 21.1 | 19.0 | 2.42 | 3.00 | 35.6 |
| in4 | onesided | 8 | 54.6 | 19.0 | - | - | 31.8 |
| in4 | delay | 7 | 26.9 | 19.0 | 1.95 | 3.14 | 24.2 |
| in5 | onesided | 20 | 60.0 | 19.0 | - | - | 59.8 |
| in5 | rejoin | 2 | 1.9 | 26.5 | 2.71 | 3.00 | 95.4 |
| in5 | delay | 11 | 18.7 | 19.0 | 2.57 | 3.00 | 27.9 |
| all | onesided | 65 | 68.0 | 19.0 | - | - | 51.8 |
| all | rejoin | 3 | 1.1 | 10.0 | 2.43 | 3.00 | 59.7 |
| all | delay | 24 | 20.4 | 19.0 | 2.48 | 3.14 | 26.6 |

case-level errors: 0
