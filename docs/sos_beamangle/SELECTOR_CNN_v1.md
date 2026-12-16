# Small 1D CNN on the path profile vs GB (additional experiment)

Cells: median top1 / top5 rank % (0 = best) / Spearman, and how many cells beat the noise rule. Reliable = < 20 % saturated. Labels = wider span (`SELECTOR_R1SPAN_v1.md`, after).

| split | scenario | cells (reliable / all) | noise rule, all | gb, all | cnn, all | cnn+gb, all | noise rule, reliable | gb, reliable | cnn, reliable | cnn+gb, reliable |
|---|---|---|---|---|---|---|---|---|---|
| test | all | 30 / 48 | 34 / 30 / 0.54 | 3 / 8 / 0.74 / 41 | 44 / 39 / 0.12 / 20 | 8 / 15 / 0.53 / 39 | 48 / 34 / 0.49 | 2 / 7 / 0.82 / 29 | 36 / 41 / 0.22 / 14 | 8 / 19 / 0.58 / 25 |
| test | R1 | 3 / 12 | 34 / 31 / 0.59 | 18 / 23 / 0.59 / 6 | 61 / 45 / -0.23 / 3 | 15 / 24 / 0.26 / 7 | 78 / 55 / 0.45 | 16 / 58 / 0.16 / 2 | 82 / 51 / 0.09 / 1 | 18 / 47 / 0.15 / 2 |
| lopo | all | 0 / 0 | - | - | - | - | - | - | - | - |
| lopo | R1 | 0 / 0 | - | - | - | - | - | - | - | - |
