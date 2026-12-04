
### cohort=control target=R_G1

| method | n | ok | secondary | target not fixed | failed | certified infeasible | crash/other | median iters | median LP solves | median audits | median repair wall [s] | audit rejections (sum) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| target | 73 | 73 | 0 | 0 | 0 | 0 | 0 | 1 | - | - | 0.3219 | - |
| conj | 73 | 1 | 0 | 0 | 72 | 0 | 0 | 2 | - | - | 1.7603 | - |
| gentest | 73 | 73 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1.2107 | 0 |
| cegar | 73 | 73 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 0.8906 | 0 |
| residual_eager | 73 | 73 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 0.8607 | 0 |
| residual | 73 | 73 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 0.8118 | 0 |

- gentest: paired deviation vs target-only on 73 ok cases: median +0.0 m, max +0.0 m (target-only median 5.1388 m)

- cegar: paired deviation vs target-only on 73 ok cases: median +0.0 m, max +0.0 m (target-only median 5.1388 m)

- residual: paired deviation vs target-only on 73 ok cases: median +0.0 m, max +0.002 m (target-only median 5.1388 m)
- residual: reduction calls median 1; undecided steps (all calls) median 9; convex fallbacks 0/0 successful; median reduction time 0.012 s

### cohort=stress target=R_G1

| method | n | ok | secondary | target not fixed | failed | certified infeasible | crash/other | median iters | median LP solves | median audits | median repair wall [s] | audit rejections (sum) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| target | 27 | 0 | 27 | 0 | 0 | 0 | 0 | 1 | - | - | 0.2372 | - |
| conj | 27 | 0 | 0 | 2 | 25 | 0 | 0 | 2 | - | - | 1.3063 | - |
| gentest | 27 | 0 | 0 | 0 | 27 | 0 | 0 | 3 | 3 | 2 | 1.8467 | 55 |
| cegar | 27 | 27 | 0 | 0 | 0 | 0 | 0 | 1 | 3 | 3 | 2.2784 | 0 |
| residual_eager | 27 | 27 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 0.9526 | 0 |
| residual | 27 | 27 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1.1963 | 0 |

- cegar: paired deviation vs target-only on 27 ok cases: median +0.5159 m, max +13.435 m (target-only median 13.0476 m)

- residual: paired deviation vs target-only on 27 ok cases: median +0.5159 m, max +13.435 m (target-only median 13.0476 m)
- residual: reduction calls median 1; undecided steps (all calls) median 10; convex fallbacks 0/0 successful; median reduction time 0.0134 s

### cohort=stress target=R_G2

| method | n | ok | secondary | target not fixed | failed | certified infeasible | crash/other | median iters | median LP solves | median audits | median repair wall [s] | audit rejections (sum) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| target | 3 | 0 | 3 | 0 | 0 | 0 | 0 | 2 | - | - | 0.3914 | - |
| conj | 3 | 0 | 0 | 0 | 3 | 0 | 0 | 12 | - | - | 1.3296 | - |
| gentest | 3 | 0 | 0 | 0 | 3 | 0 | 0 | 2 | 3 | 1 | 1.7112 | 3 |
| cegar | 3 | 0 | 0 | 0 | 3 | 0 | 0 | 2 | 4 | 1 | 0.7968 | 0 |
| residual_eager | 3 | 1 | 0 | 0 | 0 | 2 | 0 | 2 | 3 | 0 | 0.5784 | 0 |
| residual | 3 | 1 | 0 | 0 | 0 | 2 | 0 | 2 | 3 | 0 | 0.823 | 0 |

- residual: paired deviation vs target-only on 1 ok cases: median +-21.3751 m, max +-21.375 m (target-only median 82.3118 m)
- residual: reduction calls median 3; undecided steps (all calls) median 58; convex fallbacks 1/3 successful; median reduction time 0.0938 s
  - residual not ok: DEU_LocationALower-34_54_T-1/11: certified_no_preserving_repair  secondary=None
  - residual not ok: DEU_LocationALower-27_293_T-1/29: certified_no_preserving_repair  secondary=None

### cohort=stress target=R_G3

| method | n | ok | secondary | target not fixed | failed | certified infeasible | crash/other | median iters | median LP solves | median audits | median repair wall [s] | audit rejections (sum) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| target | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | - | - | 0.3281 | - |
| conj | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 2 | - | - | 0.7427 | - |
| gentest | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 2 | 2 | 1.1677 | 2 |
| cegar | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 2 | 2 | 1.638 | 0 |
| residual_eager | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 0.7563 | 0 |
| residual | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 2 | 2 | 1.3445 | 0 |

- cegar: paired deviation vs target-only on 1 ok cases: median +-0.0051 m, max +-0.005 m (target-only median 1.7428 m)

- residual: paired deviation vs target-only on 1 ok cases: median +-0.0051 m, max +-0.005 m (target-only median 1.7428 m)
- residual: reduction calls median 2; undecided steps (all calls) median 36; convex fallbacks 0/0 successful; median reduction time 0.0448 s
