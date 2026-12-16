# Learning to rank (LambdaRank) vs GB regression (additional experiment)

Cells: median top1 / top5 rank % (0 = best) / Spearman, and how many cells beat the noise rule. Reliable = < 20 % saturated. Labels = wider span (`SELECTOR_R1SPAN_v1.md`, after).

| split | scenario | cells (reliable / all) | noise rule, all | gb, all | rank, all | noise rule, reliable | gb, reliable | rank, reliable |
|---|---|---|---|---|---|---|---|
| test | all | 30 / 48 | 34 / 30 / 0.54 | 3 / 8 / 0.74 / 41 | 5 / 13 / 0.43 / 36 | 48 / 34 / 0.49 | 2 / 7 / 0.82 / 29 | 4 / 10 / 0.59 / 25 |
| test | R1 | 3 / 12 | 34 / 31 / 0.59 | 18 / 23 / 0.59 / 6 | 88 / 42 / 0.32 / 3 | 78 / 55 / 0.45 | 16 / 58 / 0.16 / 2 | 96 / 46 / 0.29 / 1 |
| lopo | all | 54 / 84 | 18 / 20 / 0.63 | 10 / 19 / 0.54 / 45 | 7 / 16 / 0.44 / 50 | 20 / 22 / 0.49 | 6 / 14 / 0.54 / 33 | 4 / 15 / 0.45 / 36 |
| lopo | R1 | 5 / 21 | 23 / 24 / 0.67 | 11 / 21 / 0.71 / 11 | 11 / 12 / 0.54 / 14 | 25 / 25 / 0.34 | 24 / 48 / 0.53 / 2 | 9 / 6 / 0.54 / 4 |
