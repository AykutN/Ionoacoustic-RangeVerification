# Izgara taraması kestiricisi, genlik kontrolü ve istatistikler (v3 izleri)

`experiments/sos_gridsearch_v3_report.py` tarafından `docs/sos_beamangle/gridsearch/summary.json` dosyasından üretildi. Kaynak: `scratchpad/gridsearch_v3/<hasta>.json` (`experiments/sos_gridsearch_v3.py`). Yeni k-Wave ya da TOPAS koşusu yok. v3 dosyalarının üzerine yazılmadı. Sayılar iki anlamlı basamağa yuvarlandı.

## 1. Yöntem

- **Izgara kestiricisi.** J(R) = ||y − s(R)||², R şablon aralığında 0,01 mm adımlarla. s(R), v3 ile aynı interpolasyondur: en yakın şablonun çevresindeki 3 şablonla Lagrange interpolasyonu. Kestirim J'nin ızgaradaki en küçük değeridir.
- **Doyma (v3 kuralı).** En küçük değer ızgaranın ilk ya da son noktasındaysa kestirim doymuştur. |sapma| kenar değerine eşit tutulur ve bir alt sınırdır. Doymuş bir dedektör RMSE-en iyi seçilemez.
- **Yerel minimum.** Kenarlar dahil ızgara minimumları sayılır. Yalnızca belirginliği J aralığının (en büyük J − en küçük J) en az %1'i olanlar sayılır.
- **Genlik kestiricisi.** min_(R,a) ||y − a·s(R)||². a her R için kapalı formda: a = yᵀs / sᵀs. a için kısıt yok.
- **Gauss-Newton (GN) referansı.** Tek dedektörler için v3 sonuçları. Problar için aynı ayarlarla (400 iterasyon) burada yeniden hesaplandı.
- **Problar.** w = 5, 10, 20 mm. Deri boyunca ±w/2 içindeki dedektörlerin ortalaması. Tüm açıklık kabul edilebilir olmalı. Gürültü tek dönüştürücünün gürültüsüdür. Pencere merkez dedektörün doğrudan varışını kullanır.
- **RMSE.** sqrt(sapma² + CRB²). R1 için sapma 30 çekilişin RMS'idir. Doymuş çekilişler kenar değeriyle girer. En az bir çekilişi doymuş olan konum R1 için doymuş sayılır.
- **İşaretler.** Bir hücrede konumların yarısından fazlası doymuşsa medyan RMSE '≥' ile işaretlenir. CRB-en iyi konum doymuşsa onun RMSE'si de '≥' ile işaretlenir.

## 2. Izgara ile Gauss-Newton farkı: RIDER-1346917136

Şablon aralığı [-9,25, 9,76] mm, 1902 ızgara noktası. '> 0,050 mm' sütunu, ızgara ile GN arasındaki farkın 0,050 mm'yi geçtiği çözüm sayısıdır. Medyan ve en büyük fark, ikisinin de doymadığı çözümler üzerindendir.

| düzey | pencere | senaryo | çözüm | fark medyanı (mm) | en büyük fark (mm) | > 0,05 mm | doymuş, ızgara | doymuş, GN | birden fazla yerel min. olan konum |
|---|---|---|---|---|---|---|---|---|---|
| tek dedektör | direct+10us | R1 | 630 | 0,0027 | 5,0 | 55 | 6 | 4 | 12 / 21 |
| tek dedektör | direct+10us | S1_fat_1445 | 21 | 0,0036 | 0,064 | 1 | 0 | 0 | 0 / 21 |
| tek dedektör | direct+10us | S2_bone_minus19 | 21 | 0,0024 | 0,0047 | 0 | 0 | 0 | 0 / 21 |
| tek dedektör | direct+10us | S3_bone_minus28 | 21 | 0,0022 | 0,0045 | 0 | 0 | 0 | 0 / 21 |
| tek dedektör | direct+30us | R1 | 630 | 0,0025 | 0,55 | 30 | 0 | 0 | 17 / 21 |
| tek dedektör | direct+30us | S1_fat_1445 | 21 | 0,0019 | 0,061 | 1 | 0 | 0 | 0 / 21 |
| tek dedektör | direct+30us | S2_bone_minus19 | 21 | 0,0028 | 0,0049 | 0 | 0 | 0 | 0 / 21 |
| tek dedektör | direct+30us | S3_bone_minus28 | 21 | 0,0026 | 0,0043 | 0 | 0 | 0 | 0 / 21 |
| tek dedektör | full | R1 | 630 | 0,0028 | 4,6 | 28 | 0 | 0 | 21 / 21 |
| tek dedektör | full | S1_fat_1445 | 21 | 0,0021 | 0,065 | 1 | 0 | 0 | 0 / 21 |
| tek dedektör | full | S2_bone_minus19 | 21 | 0,0025 | 0,0049 | 0 | 0 | 0 | 0 / 21 |
| tek dedektör | full | S3_bone_minus28 | 21 | 0,0020 | 0,0050 | 0 | 0 | 0 | 0 / 21 |
| prob 5 mm | direct+10us | R1 | 540 | 0,0028 | 1,0 | 49 | 4 | 2 | 11 / 18 |
| prob 5 mm | direct+10us | S1_fat_1445 | 18 | 0,0031 | 0,082 | 1 | 0 | 0 | 0 / 18 |
| prob 5 mm | direct+10us | S2_bone_minus19 | 18 | 0,0023 | 0,0049 | 0 | 0 | 0 | 0 / 18 |
| prob 5 mm | direct+10us | S3_bone_minus28 | 18 | 0,0033 | 0,0048 | 0 | 0 | 0 | 0 / 18 |
| prob 5 mm | direct+30us | R1 | 540 | 0,0025 | 0,45 | 17 | 0 | 0 | 16 / 18 |
| prob 5 mm | direct+30us | S1_fat_1445 | 18 | 0,0026 | 0,071 | 1 | 0 | 0 | 0 / 18 |
| prob 5 mm | direct+30us | S2_bone_minus19 | 18 | 0,0033 | 0,0050 | 0 | 0 | 0 | 0 / 18 |
| prob 5 mm | direct+30us | S3_bone_minus28 | 18 | 0,0022 | 0,0048 | 0 | 0 | 0 | 0 / 18 |
| prob 5 mm | full | R1 | 540 | 0,0028 | 3,6 | 23 | 0 | 0 | 18 / 18 |
| prob 5 mm | full | S1_fat_1445 | 18 | 0,0034 | 0,0050 | 0 | 0 | 0 | 0 / 18 |
| prob 5 mm | full | S2_bone_minus19 | 18 | 0,0026 | 0,0048 | 0 | 0 | 0 | 0 / 18 |
| prob 5 mm | full | S3_bone_minus28 | 18 | 0,0031 | 0,0046 | 0 | 0 | 0 | 0 / 18 |
| prob 10 mm | direct+10us | R1 | 360 | 0,0028 | 4,7 | 28 | 5 | 4 | 8 / 12 |
| prob 10 mm | direct+10us | S1_fat_1445 | 12 | 0,0030 | 0,0044 | 0 | 0 | 0 | 0 / 12 |
| prob 10 mm | direct+10us | S2_bone_minus19 | 12 | 0,0014 | 0,0049 | 0 | 0 | 0 | 0 / 12 |
| prob 10 mm | direct+10us | S3_bone_minus28 | 12 | 0,0032 | 0,0049 | 0 | 0 | 0 | 0 / 12 |
| prob 10 mm | direct+30us | R1 | 360 | 0,0026 | 0,34 | 15 | 0 | 0 | 12 / 12 |
| prob 10 mm | direct+30us | S1_fat_1445 | 12 | 0,0024 | 0,087 | 1 | 0 | 0 | 0 / 12 |
| prob 10 mm | direct+30us | S2_bone_minus19 | 12 | 0,0034 | 0,0046 | 0 | 0 | 0 | 0 / 12 |
| prob 10 mm | direct+30us | S3_bone_minus28 | 12 | 0,0019 | 0,0046 | 0 | 0 | 0 | 0 / 12 |
| prob 10 mm | full | R1 | 360 | 0,0027 | 3,6 | 17 | 0 | 0 | 12 / 12 |
| prob 10 mm | full | S1_fat_1445 | 12 | 0,0032 | 0,021 | 0 | 0 | 0 | 0 / 12 |
| prob 10 mm | full | S2_bone_minus19 | 12 | 0,0020 | 0,0043 | 0 | 0 | 0 | 0 / 12 |
| prob 10 mm | full | S3_bone_minus28 | 12 | 0,0029 | 0,0044 | 0 | 0 | 0 | 0 / 12 |
| prob 20 mm | direct+10us | R1 | 120 | 0,0032 | 0,42 | 11 | 2 | 0 | 4 / 4 |
| prob 20 mm | direct+10us | S1_fat_1445 | 4 | 0,0020 | 0,0048 | 0 | 0 | 0 | 0 / 4 |
| prob 20 mm | direct+10us | S2_bone_minus19 | 4 | 0,0033 | 0,0047 | 0 | 0 | 0 | 0 / 4 |
| prob 20 mm | direct+10us | S3_bone_minus28 | 4 | 0,0027 | 0,0040 | 0 | 0 | 0 | 0 / 4 |
| prob 20 mm | direct+30us | R1 | 120 | 0,0028 | 0,29 | 6 | 0 | 0 | 4 / 4 |
| prob 20 mm | direct+30us | S1_fat_1445 | 4 | 0,0034 | 0,0048 | 0 | 0 | 0 | 0 / 4 |
| prob 20 mm | direct+30us | S2_bone_minus19 | 4 | 0,0032 | 0,0044 | 0 | 0 | 0 | 0 / 4 |
| prob 20 mm | direct+30us | S3_bone_minus28 | 4 | 0,0036 | 0,0049 | 0 | 0 | 0 | 0 / 4 |
| prob 20 mm | full | R1 | 120 | 0,0026 | 3,0 | 7 | 0 | 0 | 4 / 4 |
| prob 20 mm | full | S1_fat_1445 | 4 | 0,023 | 0,095 | 1 | 0 | 0 | 0 / 4 |
| prob 20 mm | full | S2_bone_minus19 | 4 | 0,0019 | 0,0046 | 0 | 0 | 0 | 0 / 4 |
| prob 20 mm | full | S3_bone_minus28 | 4 | 0,0031 | 0,0037 | 0 | 0 | 0 | 0 / 4 |

## 2. Izgara ile Gauss-Newton farkı: RIDER-1332496276

Şablon aralığı [-5,88, 9,71] mm, 1559 ızgara noktası. '> 0,050 mm' sütunu, ızgara ile GN arasındaki farkın 0,050 mm'yi geçtiği çözüm sayısıdır. Medyan ve en büyük fark, ikisinin de doymadığı çözümler üzerindendir.

| düzey | pencere | senaryo | çözüm | fark medyanı (mm) | en büyük fark (mm) | > 0,05 mm | doymuş, ızgara | doymuş, GN | birden fazla yerel min. olan konum |
|---|---|---|---|---|---|---|---|---|---|
| tek dedektör | direct+10us | R1 | 6450 | 0,0027 | 0,82 | 368 | 510 | 499 | 215 / 215 |
| tek dedektör | direct+10us | S1_fat_1445 | 215 | 0,0029 | 0,54 | 1 | 128 | 127 | 180 / 215 |
| tek dedektör | direct+10us | S2_bone_minus19 | 215 | 0,0029 | 0,0050 | 0 | 0 | 0 | 155 / 215 |
| tek dedektör | direct+10us | S3_bone_minus28 | 215 | 0,0047 | 0,27 | 101 | 0 | 0 | 129 / 215 |
| tek dedektör | direct+30us | R1 | 6450 | 0,0028 | 2,1 | 400 | 570 | 567 | 215 / 215 |
| tek dedektör | direct+30us | S1_fat_1445 | 215 | 0,0025 | 0,65 | 5 | 130 | 130 | 174 / 215 |
| tek dedektör | direct+30us | S2_bone_minus19 | 215 | 0,0024 | 0,0050 | 0 | 0 | 0 | 122 / 215 |
| tek dedektör | direct+30us | S3_bone_minus28 | 215 | 0,0038 | 0,32 | 66 | 0 | 0 | 98 / 215 |
| tek dedektör | full | R1 | 6450 | 0,0028 | 1,8 | 392 | 492 | 491 | 215 / 215 |
| tek dedektör | full | S1_fat_1445 | 215 | 0,0032 | 0,62 | 10 | 126 | 126 | 153 / 215 |
| tek dedektör | full | S2_bone_minus19 | 215 | 0,0027 | 0,0050 | 0 | 0 | 0 | 163 / 215 |
| tek dedektör | full | S3_bone_minus28 | 215 | 0,0032 | 0,30 | 31 | 0 | 0 | 151 / 215 |
| prob 5 mm | direct+10us | R1 | 6360 | 0,0027 | 0,76 | 357 | 521 | 509 | 212 / 212 |
| prob 5 mm | direct+10us | S1_fat_1445 | 212 | 0,0023 | 0,60 | 2 | 128 | 128 | 171 / 212 |
| prob 5 mm | direct+10us | S2_bone_minus19 | 212 | 0,0025 | 0,0050 | 0 | 0 | 0 | 173 / 212 |
| prob 5 mm | direct+10us | S3_bone_minus28 | 212 | 0,062 | 0,27 | 106 | 0 | 0 | 155 / 212 |
| prob 5 mm | direct+30us | R1 | 6360 | 0,0027 | 2,0 | 375 | 577 | 577 | 212 / 212 |
| prob 5 mm | direct+30us | S1_fat_1445 | 212 | 0,0026 | 0,60 | 3 | 130 | 130 | 166 / 212 |
| prob 5 mm | direct+30us | S2_bone_minus19 | 212 | 0,0026 | 0,0050 | 0 | 0 | 0 | 147 / 212 |
| prob 5 mm | direct+30us | S3_bone_minus28 | 212 | 0,0041 | 0,33 | 78 | 0 | 0 | 123 / 212 |
| prob 5 mm | full | R1 | 6360 | 0,0027 | 1,8 | 380 | 487 | 486 | 212 / 212 |
| prob 5 mm | full | S1_fat_1445 | 212 | 0,0030 | 0,62 | 12 | 125 | 124 | 140 / 212 |
| prob 5 mm | full | S2_bone_minus19 | 212 | 0,0026 | 0,0050 | 0 | 0 | 0 | 167 / 212 |
| prob 5 mm | full | S3_bone_minus28 | 212 | 0,0030 | 0,31 | 33 | 0 | 0 | 156 / 212 |
| prob 10 mm | direct+10us | R1 | 6240 | 0,0027 | 1,4 | 449 | 545 | 542 | 208 / 208 |
| prob 10 mm | direct+10us | S1_fat_1445 | 208 | 0,0030 | 0,68 | 5 | 127 | 127 | 144 / 208 |
| prob 10 mm | direct+10us | S2_bone_minus19 | 208 | 0,0020 | 0,0050 | 0 | 0 | 0 | 183 / 208 |
| prob 10 mm | direct+10us | S3_bone_minus28 | 208 | 0,14 | 0,30 | 117 | 0 | 0 | 176 / 208 |
| prob 10 mm | direct+30us | R1 | 6240 | 0,0028 | 1,5 | 456 | 577 | 577 | 208 / 208 |
| prob 10 mm | direct+30us | S1_fat_1445 | 208 | 0,0026 | 0,65 | 5 | 129 | 129 | 138 / 208 |
| prob 10 mm | direct+30us | S2_bone_minus19 | 208 | 0,0024 | 0,0050 | 0 | 0 | 0 | 172 / 208 |
| prob 10 mm | direct+30us | S3_bone_minus28 | 208 | 0,13 | 0,35 | 105 | 0 | 0 | 167 / 208 |
| prob 10 mm | full | R1 | 6240 | 0,0027 | 2,7 | 409 | 470 | 463 | 208 / 208 |
| prob 10 mm | full | S1_fat_1445 | 208 | 0,0027 | 0,67 | 16 | 123 | 123 | 114 / 208 |
| prob 10 mm | full | S2_bone_minus19 | 208 | 0,0024 | 0,0050 | 0 | 0 | 0 | 178 / 208 |
| prob 10 mm | full | S3_bone_minus28 | 208 | 0,0032 | 0,36 | 40 | 0 | 0 | 168 / 208 |
| prob 20 mm | direct+10us | R1 | 5970 | 0,0027 | 1,4 | 395 | 456 | 454 | 199 / 199 |
| prob 20 mm | direct+10us | S1_fat_1445 | 199 | 0,0031 | 0,62 | 16 | 99 | 99 | 86 / 199 |
| prob 20 mm | direct+10us | S2_bone_minus19 | 199 | 0,0024 | 0,24 | 7 | 0 | 0 | 199 / 199 |
| prob 20 mm | direct+10us | S3_bone_minus28 | 199 | 0,0032 | 0,39 | 50 | 0 | 0 | 179 / 199 |
| prob 20 mm | direct+30us | R1 | 5970 | 0,0027 | 1,3 | 482 | 437 | 437 | 199 / 199 |
| prob 20 mm | direct+30us | S1_fat_1445 | 199 | 0,0029 | 0,60 | 17 | 99 | 99 | 86 / 199 |
| prob 20 mm | direct+30us | S2_bone_minus19 | 199 | 0,0028 | 0,28 | 1 | 0 | 0 | 178 / 199 |
| prob 20 mm | direct+30us | S3_bone_minus28 | 199 | 0,0033 | 0,43 | 45 | 0 | 0 | 173 / 199 |
| prob 20 mm | full | R1 | 5970 | 0,0028 | 9,5 | 574 | 484 | 450 | 199 / 199 |
| prob 20 mm | full | S1_fat_1445 | 199 | 0,0032 | 0,64 | 26 | 88 | 88 | 92 / 199 |
| prob 20 mm | full | S2_bone_minus19 | 199 | 0,0027 | 0,0050 | 0 | 0 | 0 | 182 / 199 |
| prob 20 mm | full | S3_bone_minus28 | 199 | 0,0030 | 0,39 | 25 | 0 | 0 | 176 / 199 |

## 2. Izgara ile Gauss-Newton farkı: RIDER-1532432635

Şablon aralığı [-10,5, 5,42] mm, 1589 ızgara noktası. '> 0,050 mm' sütunu, ızgara ile GN arasındaki farkın 0,050 mm'yi geçtiği çözüm sayısıdır. Medyan ve en büyük fark, ikisinin de doymadığı çözümler üzerindendir.

| düzey | pencere | senaryo | çözüm | fark medyanı (mm) | en büyük fark (mm) | > 0,05 mm | doymuş, ızgara | doymuş, GN | birden fazla yerel min. olan konum |
|---|---|---|---|---|---|---|---|---|---|
| tek dedektör | direct+10us | R1 | 7230 | 0,0028 | 14 | 744 | 887 | 819 | 200 / 241 |
| tek dedektör | direct+10us | S1_fat_1445 | 241 | 0,0026 | 0,83 | 11 | 29 | 27 | 22 / 241 |
| tek dedektör | direct+10us | S2_bone_minus19 | 241 | 0,0031 | 7,9 | 26 | 0 | 0 | 9 / 241 |
| tek dedektör | direct+10us | S3_bone_minus28 | 241 | 0,0030 | 12 | 42 | 0 | 0 | 33 / 241 |
| tek dedektör | direct+30us | R1 | 7230 | 0,0027 | 14 | 621 | 786 | 670 | 207 / 241 |
| tek dedektör | direct+30us | S1_fat_1445 | 241 | 0,0027 | 9,3 | 18 | 17 | 17 | 15 / 241 |
| tek dedektör | direct+30us | S2_bone_minus19 | 241 | 0,0027 | 1,3 | 22 | 0 | 0 | 2 / 241 |
| tek dedektör | direct+30us | S3_bone_minus28 | 241 | 0,0028 | 9,5 | 16 | 0 | 0 | 11 / 241 |
| tek dedektör | full | R1 | 7230 | 0,0028 | 13 | 633 | 602 | 526 | 204 / 241 |
| tek dedektör | full | S1_fat_1445 | 241 | 0,0031 | 2,2 | 38 | 14 | 14 | 0 / 241 |
| tek dedektör | full | S2_bone_minus19 | 241 | 0,0027 | 0,40 | 24 | 0 | 0 | 0 / 241 |
| tek dedektör | full | S3_bone_minus28 | 241 | 0,0029 | 0,40 | 25 | 0 | 0 | 0 / 241 |
| prob 5 mm | direct+10us | R1 | 6990 | 0,0028 | 13 | 691 | 849 | 779 | 192 / 233 |
| prob 5 mm | direct+10us | S1_fat_1445 | 233 | 0,0026 | 0,75 | 13 | 26 | 24 | 20 / 233 |
| prob 5 mm | direct+10us | S2_bone_minus19 | 233 | 0,0037 | 7,5 | 25 | 0 | 0 | 7 / 233 |
| prob 5 mm | direct+10us | S3_bone_minus28 | 233 | 0,0032 | 11 | 34 | 0 | 0 | 31 / 233 |
| prob 5 mm | direct+30us | R1 | 6990 | 0,0027 | 14 | 610 | 750 | 638 | 196 / 233 |
| prob 5 mm | direct+30us | S1_fat_1445 | 233 | 0,0029 | 9,3 | 15 | 15 | 15 | 14 / 233 |
| prob 5 mm | direct+30us | S2_bone_minus19 | 233 | 0,0031 | 1,4 | 27 | 0 | 0 | 0 / 233 |
| prob 5 mm | direct+30us | S3_bone_minus28 | 233 | 0,0028 | 9,1 | 17 | 0 | 0 | 11 / 233 |
| prob 5 mm | full | R1 | 6990 | 0,0028 | 13 | 614 | 571 | 500 | 190 / 233 |
| prob 5 mm | full | S1_fat_1445 | 233 | 0,0026 | 1,3 | 32 | 12 | 12 | 0 / 233 |
| prob 5 mm | full | S2_bone_minus19 | 233 | 0,0030 | 0,36 | 23 | 0 | 0 | 0 / 233 |
| prob 5 mm | full | S3_bone_minus28 | 233 | 0,0029 | 0,50 | 25 | 0 | 0 | 0 / 233 |
| prob 10 mm | direct+10us | R1 | 6690 | 0,0027 | 13 | 572 | 786 | 742 | 178 / 223 |
| prob 10 mm | direct+10us | S1_fat_1445 | 223 | 0,0026 | 0,44 | 18 | 21 | 19 | 18 / 223 |
| prob 10 mm | direct+10us | S2_bone_minus19 | 223 | 0,0030 | 0,61 | 20 | 0 | 0 | 1 / 223 |
| prob 10 mm | direct+10us | S3_bone_minus28 | 223 | 0,0028 | 11 | 20 | 0 | 0 | 13 / 223 |
| prob 10 mm | direct+30us | R1 | 6690 | 0,0028 | 14 | 624 | 697 | 603 | 179 / 223 |
| prob 10 mm | direct+30us | S1_fat_1445 | 223 | 0,0025 | 9,2 | 19 | 11 | 11 | 13 / 223 |
| prob 10 mm | direct+30us | S2_bone_minus19 | 223 | 0,0029 | 0,84 | 14 | 0 | 0 | 0 / 223 |
| prob 10 mm | direct+30us | S3_bone_minus28 | 223 | 0,0025 | 7,7 | 20 | 0 | 0 | 10 / 223 |
| prob 10 mm | full | R1 | 6690 | 0,0028 | 13 | 556 | 535 | 472 | 162 / 223 |
| prob 10 mm | full | S1_fat_1445 | 223 | 0,0031 | 1,3 | 25 | 8 | 8 | 0 / 223 |
| prob 10 mm | full | S2_bone_minus19 | 223 | 0,0029 | 0,28 | 15 | 0 | 0 | 0 / 223 |
| prob 10 mm | full | S3_bone_minus28 | 223 | 0,0024 | 0,47 | 26 | 0 | 0 | 0 / 223 |
| prob 20 mm | direct+10us | R1 | 6120 | 0,0028 | 15 | 539 | 680 | 644 | 133 / 204 |
| prob 20 mm | direct+10us | S1_fat_1445 | 204 | 0,0025 | 0,34 | 10 | 16 | 13 | 16 / 204 |
| prob 20 mm | direct+10us | S2_bone_minus19 | 204 | 0,0024 | 0,54 | 20 | 0 | 0 | 0 / 204 |
| prob 20 mm | direct+10us | S3_bone_minus28 | 204 | 0,0027 | 2,5 | 22 | 0 | 0 | 1 / 204 |
| prob 20 mm | direct+30us | R1 | 6120 | 0,0028 | 12 | 553 | 634 | 523 | 139 / 204 |
| prob 20 mm | direct+30us | S1_fat_1445 | 204 | 0,0026 | 8,8 | 12 | 6 | 5 | 12 / 204 |
| prob 20 mm | direct+30us | S2_bone_minus19 | 204 | 0,0026 | 0,43 | 18 | 0 | 0 | 0 / 204 |
| prob 20 mm | direct+30us | S3_bone_minus28 | 204 | 0,0030 | 4,4 | 25 | 0 | 0 | 1 / 204 |
| prob 20 mm | full | R1 | 6120 | 0,0028 | 12 | 524 | 506 | 422 | 128 / 204 |
| prob 20 mm | full | S1_fat_1445 | 204 | 0,0026 | 1,0 | 18 | 0 | 0 | 0 / 204 |
| prob 20 mm | full | S2_bone_minus19 | 204 | 0,0026 | 0,22 | 6 | 0 | 0 | 0 / 204 |
| prob 20 mm | full | S3_bone_minus28 | 204 | 0,0028 | 1,6 | 28 | 0 | 0 | 0 / 204 |

Farkın 0,05 mm'yi geçtiği tüm çözümler `gridsearch/differences.csv`, J'nin birden fazla yerel minimumu olan tüm çözümler `gridsearch/multiple_minima.csv` dosyasındadır.

## 3. Genlik kestiricisi

Genlik kestiricisinin sapması ile ızgara kestiricisinin sapması arasındaki fark (ikisinin de doymadığı çözümler).

| hasta | düzey | pencere | senaryo | fark medyanı (mm) | en büyük fark (mm) | > 0,05 mm | doymuş, genlik | negatif a | a medyanı |
|---|---|---|---|---|---|---|---|---|---|
| RIDER-1346917136 | tek dedektör | direct+10us | R1 | 0,16 | 9,6 | 476 | 3 | 0 | 0,991 |
| RIDER-1346917136 | tek dedektör | direct+10us | S1_fat_1445 | 0,37 | 0,80 | 19 | 0 | 0 | 1,07 |
| RIDER-1346917136 | tek dedektör | direct+10us | S2_bone_minus19 | 0,040 | 0,52 | 9 | 0 | 0 | 0,998 |
| RIDER-1346917136 | tek dedektör | direct+10us | S3_bone_minus28 | 0,040 | 1,1 | 10 | 0 | 0 | 0,992 |
| RIDER-1346917136 | tek dedektör | direct+30us | R1 | 0,12 | 3,6 | 436 | 0 | 0 | 0,985 |
| RIDER-1346917136 | tek dedektör | direct+30us | S1_fat_1445 | 0,29 | 0,67 | 19 | 0 | 0 | 1,06 |
| RIDER-1346917136 | tek dedektör | direct+30us | S2_bone_minus19 | 0,020 | 0,27 | 8 | 0 | 0 | 0,996 |
| RIDER-1346917136 | tek dedektör | direct+30us | S3_bone_minus28 | 0,040 | 0,53 | 10 | 0 | 0 | 0,990 |
| RIDER-1346917136 | tek dedektör | full | R1 | 0,11 | 16 | 419 | 2 | 0 | 0,964 |
| RIDER-1346917136 | tek dedektör | full | S1_fat_1445 | 0,14 | 0,27 | 12 | 0 | 0 | 1,03 |
| RIDER-1346917136 | tek dedektör | full | S2_bone_minus19 | 0,0100 | 0,090 | 4 | 0 | 0 | 1,00 |
| RIDER-1346917136 | tek dedektör | full | S3_bone_minus28 | 0,0100 | 0,18 | 6 | 0 | 0 | 0,995 |
| RIDER-1346917136 | prob 5 mm | direct+10us | R1 | 0,16 | 8,4 | 412 | 2 | 0 | 0,992 |
| RIDER-1346917136 | prob 5 mm | direct+10us | S1_fat_1445 | 0,44 | 0,83 | 18 | 0 | 0 | 1,07 |
| RIDER-1346917136 | prob 5 mm | direct+10us | S2_bone_minus19 | 0,040 | 0,45 | 8 | 0 | 0 | 0,995 |
| RIDER-1346917136 | prob 5 mm | direct+10us | S3_bone_minus28 | 0,075 | 0,90 | 9 | 0 | 0 | 0,989 |
| RIDER-1346917136 | prob 5 mm | direct+30us | R1 | 0,12 | 3,4 | 386 | 0 | 0 | 0,985 |
| RIDER-1346917136 | prob 5 mm | direct+30us | S1_fat_1445 | 0,34 | 0,68 | 18 | 0 | 0 | 1,06 |
| RIDER-1346917136 | prob 5 mm | direct+30us | S2_bone_minus19 | 0,025 | 0,24 | 7 | 0 | 0 | 0,995 |
| RIDER-1346917136 | prob 5 mm | direct+30us | S3_bone_minus28 | 0,065 | 0,48 | 9 | 0 | 0 | 0,987 |
| RIDER-1346917136 | prob 5 mm | full | R1 | 0,100 | 16 | 363 | 2 | 0 | 0,964 |
| RIDER-1346917136 | prob 5 mm | full | S1_fat_1445 | 0,15 | 0,26 | 11 | 0 | 0 | 1,03 |
| RIDER-1346917136 | prob 5 mm | full | S2_bone_minus19 | 0,0100 | 0,070 | 2 | 0 | 0 | 1,00 |
| RIDER-1346917136 | prob 5 mm | full | S3_bone_minus28 | 0,0100 | 0,15 | 6 | 0 | 0 | 0,996 |
| RIDER-1346917136 | prob 10 mm | direct+10us | R1 | 0,15 | 9,3 | 274 | 5 | 0 | 0,992 |
| RIDER-1346917136 | prob 10 mm | direct+10us | S1_fat_1445 | 0,46 | 0,81 | 12 | 0 | 0 | 1,07 |
| RIDER-1346917136 | prob 10 mm | direct+10us | S2_bone_minus19 | 0,035 | 0,26 | 5 | 0 | 0 | 0,996 |
| RIDER-1346917136 | prob 10 mm | direct+10us | S3_bone_minus28 | 0,075 | 0,55 | 6 | 0 | 0 | 0,988 |
| RIDER-1346917136 | prob 10 mm | direct+30us | R1 | 0,11 | 2,9 | 261 | 0 | 0 | 0,985 |
| RIDER-1346917136 | prob 10 mm | direct+30us | S1_fat_1445 | 0,29 | 0,60 | 12 | 0 | 0 | 1,06 |
| RIDER-1346917136 | prob 10 mm | direct+30us | S2_bone_minus19 | 0,020 | 0,15 | 4 | 0 | 0 | 0,995 |
| RIDER-1346917136 | prob 10 mm | direct+30us | S3_bone_minus28 | 0,065 | 0,32 | 6 | 0 | 0 | 0,986 |
| RIDER-1346917136 | prob 10 mm | full | R1 | 0,100 | 14 | 249 | 0 | 0 | 0,963 |
| RIDER-1346917136 | prob 10 mm | full | S1_fat_1445 | 0,10 | 0,26 | 10 | 0 | 0 | 1,03 |
| RIDER-1346917136 | prob 10 mm | full | S2_bone_minus19 | 0,0100 | 0,040 | 0 | 0 | 0 | 1,00 |
| RIDER-1346917136 | prob 10 mm | full | S3_bone_minus28 | 0,015 | 0,090 | 3 | 0 | 0 | 0,995 |
| RIDER-1346917136 | prob 20 mm | direct+10us | R1 | 0,14 | 1,9 | 96 | 0 | 0 | 0,987 |
| RIDER-1346917136 | prob 20 mm | direct+10us | S1_fat_1445 | 0,48 | 0,54 | 4 | 0 | 0 | 1,08 |
| RIDER-1346917136 | prob 20 mm | direct+10us | S2_bone_minus19 | 0,030 | 0,050 | 0 | 0 | 0 | 0,995 |
| RIDER-1346917136 | prob 20 mm | direct+10us | S3_bone_minus28 | 0,12 | 0,17 | 4 | 0 | 0 | 0,982 |
| RIDER-1346917136 | prob 20 mm | direct+30us | R1 | 0,13 | 1,7 | 95 | 0 | 0 | 0,981 |
| RIDER-1346917136 | prob 20 mm | direct+30us | S1_fat_1445 | 0,29 | 0,34 | 4 | 0 | 0 | 1,06 |
| RIDER-1346917136 | prob 20 mm | direct+30us | S2_bone_minus19 | 0,025 | 0,050 | 0 | 0 | 0 | 0,994 |
| RIDER-1346917136 | prob 20 mm | direct+30us | S3_bone_minus28 | 0,090 | 0,12 | 4 | 0 | 0 | 0,980 |
| RIDER-1346917136 | prob 20 mm | full | R1 | 0,14 | 11 | 84 | 0 | 0 | 0,958 |
| RIDER-1346917136 | prob 20 mm | full | S1_fat_1445 | 0,14 | 0,22 | 4 | 0 | 0 | 1,03 |
| RIDER-1346917136 | prob 20 mm | full | S2_bone_minus19 | 0,0050 | 0,0100 | 0 | 0 | 0 | 0,998 |
| RIDER-1346917136 | prob 20 mm | full | S3_bone_minus28 | 0,035 | 0,040 | 0 | 0 | 0 | 0,989 |
| RIDER-1332496276 | tek dedektör | direct+10us | R1 | 0,060 | 9,9 | 3354 | 489 | 198 | 0,966 |
| RIDER-1332496276 | tek dedektör | direct+10us | S1_fat_1445 | 0,73 | 9,8 | 87 | 147 | 0 | 0,983 |
| RIDER-1332496276 | tek dedektör | direct+10us | S2_bone_minus19 | 0,0100 | 0,100 | 9 | 0 | 0 | 1,02 |
| RIDER-1332496276 | tek dedektör | direct+10us | S3_bone_minus28 | 0,030 | 0,26 | 86 | 0 | 0 | 1,02 |
| RIDER-1332496276 | tek dedektör | direct+30us | R1 | 0,060 | 8,8 | 3208 | 525 | 152 | 0,965 |
| RIDER-1332496276 | tek dedektör | direct+30us | S1_fat_1445 | 0,34 | 0,74 | 85 | 130 | 5 | 0,975 |
| RIDER-1332496276 | tek dedektör | direct+30us | S2_bone_minus19 | 0,0100 | 0,070 | 2 | 0 | 0 | 1,02 |
| RIDER-1332496276 | tek dedektör | direct+30us | S3_bone_minus28 | 0,030 | 0,28 | 68 | 0 | 0 | 1,03 |
| RIDER-1332496276 | tek dedektör | full | R1 | 0,070 | 15 | 3663 | 392 | 177 | 0,938 |
| RIDER-1332496276 | tek dedektör | full | S1_fat_1445 | 0,040 | 0,93 | 53 | 118 | 8 | 0,907 |
| RIDER-1332496276 | tek dedektör | full | S2_bone_minus19 | 0,0100 | 0,040 | 0 | 0 | 0 | 1,01 |
| RIDER-1332496276 | tek dedektör | full | S3_bone_minus28 | 0,030 | 0,26 | 57 | 0 | 0 | 1,02 |
| RIDER-1332496276 | prob 5 mm | direct+10us | R1 | 0,080 | 10 | 3565 | 536 | 192 | 0,966 |
| RIDER-1332496276 | prob 5 mm | direct+10us | S1_fat_1445 | 0,95 | 11 | 83 | 148 | 0 | 1,01 |
| RIDER-1332496276 | prob 5 mm | direct+10us | S2_bone_minus19 | 0,020 | 0,100 | 10 | 0 | 0 | 1,02 |
| RIDER-1332496276 | prob 5 mm | direct+10us | S3_bone_minus28 | 0,040 | 0,25 | 97 | 0 | 0 | 1,03 |
| RIDER-1332496276 | prob 5 mm | direct+30us | R1 | 0,070 | 8,3 | 3405 | 539 | 147 | 0,965 |
| RIDER-1332496276 | prob 5 mm | direct+30us | S1_fat_1445 | 0,42 | 0,83 | 84 | 138 | 5 | 0,998 |
| RIDER-1332496276 | prob 5 mm | direct+30us | S2_bone_minus19 | 0,020 | 0,050 | 0 | 0 | 0 | 1,02 |
| RIDER-1332496276 | prob 5 mm | direct+30us | S3_bone_minus28 | 0,040 | 0,28 | 81 | 0 | 0 | 1,03 |
| RIDER-1332496276 | prob 5 mm | full | R1 | 0,090 | 15 | 3781 | 389 | 172 | 0,938 |
| RIDER-1332496276 | prob 5 mm | full | S1_fat_1445 | 0,050 | 0,98 | 64 | 118 | 7 | 0,915 |
| RIDER-1332496276 | prob 5 mm | full | S2_bone_minus19 | 0,0100 | 0,040 | 0 | 0 | 0 | 1,01 |
| RIDER-1332496276 | prob 5 mm | full | S3_bone_minus28 | 0,030 | 0,26 | 68 | 0 | 0 | 1,02 |
| RIDER-1332496276 | prob 10 mm | direct+10us | R1 | 0,13 | 11 | 4212 | 648 | 170 | 0,965 |
| RIDER-1332496276 | prob 10 mm | direct+10us | S1_fat_1445 | 1,2 | 8,5 | 80 | 151 | 0 | 1,12 |
| RIDER-1332496276 | prob 10 mm | direct+10us | S2_bone_minus19 | 0,035 | 0,11 | 77 | 0 | 0 | 1,02 |
| RIDER-1332496276 | prob 10 mm | direct+10us | S3_bone_minus28 | 0,11 | 0,24 | 139 | 0 | 0 | 1,03 |
| RIDER-1332496276 | prob 10 mm | direct+30us | R1 | 0,12 | 7,9 | 4119 | 581 | 123 | 0,965 |
| RIDER-1332496276 | prob 10 mm | direct+30us | S1_fat_1445 | 0,53 | 0,79 | 77 | 142 | 2 | 1,05 |
| RIDER-1332496276 | prob 10 mm | direct+30us | S2_bone_minus19 | 0,030 | 0,100 | 61 | 0 | 0 | 1,02 |
| RIDER-1332496276 | prob 10 mm | direct+30us | S3_bone_minus28 | 0,040 | 0,28 | 93 | 0 | 0 | 1,03 |
| RIDER-1332496276 | prob 10 mm | full | R1 | 0,13 | 8,6 | 4257 | 409 | 162 | 0,938 |
| RIDER-1332496276 | prob 10 mm | full | S1_fat_1445 | 0,080 | 0,95 | 73 | 119 | 4 | 0,936 |
| RIDER-1332496276 | prob 10 mm | full | S2_bone_minus19 | 0,020 | 0,070 | 24 | 0 | 0 | 1,01 |
| RIDER-1332496276 | prob 10 mm | full | S3_bone_minus28 | 0,050 | 0,27 | 97 | 0 | 0 | 1,02 |
| RIDER-1332496276 | prob 20 mm | direct+10us | R1 | 0,55 | 11 | 5053 | 748 | 132 | 0,958 |
| RIDER-1332496276 | prob 20 mm | direct+10us | S1_fat_1445 | 1,7 | 2,0 | 100 | 142 | 0 | 1,35 |
| RIDER-1332496276 | prob 20 mm | direct+10us | S2_bone_minus19 | 0,15 | 0,34 | 136 | 0 | 0 | 1,02 |
| RIDER-1332496276 | prob 20 mm | direct+10us | S3_bone_minus28 | 0,23 | 0,78 | 154 | 0 | 0 | 1,04 |
| RIDER-1332496276 | prob 20 mm | direct+30us | R1 | 0,33 | 9,1 | 4793 | 481 | 94 | 0,965 |
| RIDER-1332496276 | prob 20 mm | direct+30us | S1_fat_1445 | 0,45 | 0,79 | 94 | 101 | 0 | 1,07 |
| RIDER-1332496276 | prob 20 mm | direct+30us | S2_bone_minus19 | 0,080 | 0,44 | 120 | 0 | 0 | 1,02 |
| RIDER-1332496276 | prob 20 mm | direct+30us | S3_bone_minus28 | 0,12 | 0,60 | 128 | 0 | 0 | 1,03 |
| RIDER-1332496276 | prob 20 mm | full | R1 | 0,22 | 13 | 4656 | 360 | 134 | 0,940 |
| RIDER-1332496276 | prob 20 mm | full | S1_fat_1445 | 0,12 | 0,93 | 88 | 77 | 0 | 0,934 |
| RIDER-1332496276 | prob 20 mm | full | S2_bone_minus19 | 0,030 | 0,11 | 55 | 0 | 0 | 1,01 |
| RIDER-1332496276 | prob 20 mm | full | S3_bone_minus28 | 0,060 | 0,42 | 113 | 0 | 0 | 1,01 |
| RIDER-1532432635 | tek dedektör | direct+10us | R1 | 0,050 | 14 | 3348 | 840 | 23 | 0,978 |
| RIDER-1532432635 | tek dedektör | direct+10us | S1_fat_1445 | 0,080 | 3,6 | 129 | 26 | 0 | 0,996 |
| RIDER-1532432635 | tek dedektör | direct+10us | S2_bone_minus19 | 0,100 | 6,8 | 132 | 0 | 0 | 0,990 |
| RIDER-1532432635 | tek dedektör | direct+10us | S3_bone_minus28 | 0,12 | 5,6 | 136 | 0 | 0 | 0,976 |
| RIDER-1532432635 | tek dedektör | direct+30us | R1 | 0,070 | 12 | 3725 | 819 | 22 | 0,973 |
| RIDER-1532432635 | tek dedektör | direct+30us | S1_fat_1445 | 0,090 | 9,0 | 145 | 15 | 0 | 0,996 |
| RIDER-1532432635 | tek dedektör | direct+30us | S2_bone_minus19 | 0,14 | 4,3 | 144 | 0 | 0 | 0,989 |
| RIDER-1532432635 | tek dedektör | direct+30us | S3_bone_minus28 | 0,14 | 7,3 | 150 | 0 | 0 | 0,974 |
| RIDER-1532432635 | tek dedektör | full | R1 | 0,050 | 12 | 3359 | 555 | 22 | 0,954 |
| RIDER-1532432635 | tek dedektör | full | S1_fat_1445 | 0,050 | 3,4 | 118 | 0 | 0 | 0,990 |
| RIDER-1532432635 | tek dedektör | full | S2_bone_minus19 | 0,040 | 1,2 | 117 | 0 | 0 | 0,988 |
| RIDER-1532432635 | tek dedektör | full | S3_bone_minus28 | 0,14 | 1,7 | 165 | 0 | 0 | 0,959 |
| RIDER-1532432635 | prob 5 mm | direct+10us | R1 | 0,050 | 14 | 3213 | 806 | 20 | 0,980 |
| RIDER-1532432635 | prob 5 mm | direct+10us | S1_fat_1445 | 0,080 | 3,5 | 124 | 24 | 0 | 1,00 |
| RIDER-1532432635 | prob 5 mm | direct+10us | S2_bone_minus19 | 0,100 | 6,5 | 126 | 0 | 0 | 0,991 |
| RIDER-1532432635 | prob 5 mm | direct+10us | S3_bone_minus28 | 0,090 | 5,2 | 133 | 0 | 0 | 0,977 |
| RIDER-1532432635 | prob 5 mm | direct+30us | R1 | 0,070 | 12 | 3615 | 775 | 20 | 0,974 |
| RIDER-1532432635 | prob 5 mm | direct+30us | S1_fat_1445 | 0,075 | 9,0 | 141 | 13 | 0 | 1,00 |
| RIDER-1532432635 | prob 5 mm | direct+30us | S2_bone_minus19 | 0,14 | 4,1 | 136 | 0 | 0 | 0,989 |
| RIDER-1532432635 | prob 5 mm | direct+30us | S3_bone_minus28 | 0,13 | 7,2 | 149 | 0 | 0 | 0,974 |
| RIDER-1532432635 | prob 5 mm | full | R1 | 0,050 | 11 | 3201 | 526 | 20 | 0,954 |
| RIDER-1532432635 | prob 5 mm | full | S1_fat_1445 | 0,040 | 3,1 | 109 | 0 | 0 | 0,993 |
| RIDER-1532432635 | prob 5 mm | full | S2_bone_minus19 | 0,050 | 1,2 | 114 | 0 | 0 | 0,989 |
| RIDER-1532432635 | prob 5 mm | full | S3_bone_minus28 | 0,14 | 1,7 | 163 | 0 | 0 | 0,962 |
| RIDER-1532432635 | prob 10 mm | direct+10us | R1 | 0,050 | 14 | 2930 | 766 | 17 | 0,984 |
| RIDER-1532432635 | prob 10 mm | direct+10us | S1_fat_1445 | 0,070 | 2,2 | 116 | 20 | 0 | 1,01 |
| RIDER-1532432635 | prob 10 mm | direct+10us | S2_bone_minus19 | 0,080 | 5,6 | 113 | 0 | 0 | 0,990 |
| RIDER-1532432635 | prob 10 mm | direct+10us | S3_bone_minus28 | 0,070 | 5,1 | 119 | 1 | 0 | 0,978 |
| RIDER-1532432635 | prob 10 mm | direct+30us | R1 | 0,070 | 12 | 3353 | 726 | 17 | 0,976 |
| RIDER-1532432635 | prob 10 mm | direct+30us | S1_fat_1445 | 0,090 | 3,3 | 130 | 8 | 0 | 1,01 |
| RIDER-1532432635 | prob 10 mm | direct+30us | S2_bone_minus19 | 0,12 | 3,6 | 126 | 0 | 0 | 0,989 |
| RIDER-1532432635 | prob 10 mm | direct+30us | S3_bone_minus28 | 0,11 | 6,1 | 133 | 1 | 0 | 0,972 |
| RIDER-1532432635 | prob 10 mm | full | R1 | 0,050 | 10 | 2950 | 489 | 17 | 0,956 |
| RIDER-1532432635 | prob 10 mm | full | S1_fat_1445 | 0,040 | 2,8 | 101 | 0 | 0 | 1,000 |
| RIDER-1532432635 | prob 10 mm | full | S2_bone_minus19 | 0,040 | 1,1 | 107 | 0 | 0 | 0,991 |
| RIDER-1532432635 | prob 10 mm | full | S3_bone_minus28 | 0,090 | 1,5 | 137 | 0 | 0 | 0,976 |
| RIDER-1532432635 | prob 20 mm | direct+10us | R1 | 0,040 | 15 | 2611 | 838 | 12 | 0,990 |
| RIDER-1532432635 | prob 20 mm | direct+10us | S1_fat_1445 | 0,060 | 3,2 | 116 | 35 | 0 | 1,01 |
| RIDER-1532432635 | prob 20 mm | direct+10us | S2_bone_minus19 | 0,060 | 3,2 | 106 | 7 | 0 | 0,993 |
| RIDER-1532432635 | prob 20 mm | direct+10us | S3_bone_minus28 | 0,060 | 5,5 | 112 | 18 | 0 | 0,986 |
| RIDER-1532432635 | prob 20 mm | direct+30us | R1 | 0,080 | 13 | 3144 | 725 | 12 | 0,976 |
| RIDER-1532432635 | prob 20 mm | direct+30us | S1_fat_1445 | 0,13 | 2,1 | 144 | 24 | 0 | 1,02 |
| RIDER-1532432635 | prob 20 mm | direct+30us | S2_bone_minus19 | 0,070 | 2,7 | 111 | 3 | 0 | 0,989 |
| RIDER-1532432635 | prob 20 mm | direct+30us | S3_bone_minus28 | 0,100 | 3,5 | 132 | 19 | 0 | 0,971 |
| RIDER-1532432635 | prob 20 mm | full | R1 | 0,040 | 9,3 | 2543 | 488 | 11 | 0,964 |
| RIDER-1532432635 | prob 20 mm | full | S1_fat_1445 | 0,055 | 1,5 | 102 | 0 | 0 | 1,01 |
| RIDER-1532432635 | prob 20 mm | full | S2_bone_minus19 | 0,030 | 0,85 | 84 | 0 | 0 | 0,994 |
| RIDER-1532432635 | prob 20 mm | full | S3_bone_minus28 | 0,075 | 1,3 | 117 | 0 | 0 | 0,983 |

## 4. CRB-en iyi konumun RMSE'si ve CRB-RMSE korelasyonu: RIDER-1346917136

Izgara kestiricisinin sapmasıyla. 'oran' = CRB-en iyi konumun RMSE'si / medyan RMSE. ρ = konumlar üzerinde CRB ile RMSE arasındaki Spearman korelasyonu.

| düzey | pencere | senaryo | konum | doymuş konum | CRB-en iyi RMSE (mm) | medyan RMSE (mm) | oran | en iyi RMSE (mm) | aynı konum | ρ (p) |
|---|---|---|---|---|---|---|---|---|---|---|
| tek dedektör | direct+10us | R1 | 21 | 6 | 1,6 | 1,6 | 1,0 | 0,89 | hayır | 0,71 (0.0003) |
| tek dedektör | direct+10us | S1_fat_1445 | 21 | 0 | 0,55 | 0,61 | 0,89 | 0,036 | hayır | 0,90 (4e-08) |
| tek dedektör | direct+10us | S2_bone_minus19 | 21 | 0 | 0,14 | 0,058 | 2,4 | 0,014 | hayır | 0,15 (0.5) |
| tek dedektör | direct+10us | S3_bone_minus28 | 21 | 0 | 0,19 | 0,11 | 1,7 | 0,015 | hayır | 0,29 (0.2) |
| tek dedektör | direct+30us | R1 | 21 | 0 | 1,6 | 0,99 | 1,6 | 0,79 | hayır | -0,91 (1e-08) |
| tek dedektör | direct+30us | S1_fat_1445 | 21 | 0 | 0,55 | 0,55 | 1,0 | 0,019 | hayır | 0,84 (2e-06) |
| tek dedektör | direct+30us | S2_bone_minus19 | 21 | 0 | 0,096 | 0,057 | 1,7 | 0,018 | hayır | -0,27 (0.2) |
| tek dedektör | direct+30us | S3_bone_minus28 | 21 | 0 | 0,12 | 0,095 | 1,2 | 0,012 | hayır | 0,17 (0.5) |
| tek dedektör | full | R1 | 21 | 0 | 1,4 | 1,3 | 1,1 | 0,88 | hayır | 0,53 (0.01) |
| tek dedektör | full | S1_fat_1445 | 21 | 0 | 0,12 | 0,75 | 0,15 | 0,046 | hayır | 1,00 (2e-21) |
| tek dedektör | full | S2_bone_minus19 | 21 | 0 | 0,0084 | 0,086 | 0,099 | 0,0084 | evet | 0,097 (0.7) |
| tek dedektör | full | S3_bone_minus28 | 21 | 0 | 0,045 | 0,15 | 0,31 | 0,045 | evet | -0,038 (0.9) |
| prob 5 mm | direct+10us | R1 | 18 | 4 | 1,6 | 1,8 | 0,89 | 0,85 | hayır | 0,75 (0.0004) |
| prob 5 mm | direct+10us | S1_fat_1445 | 18 | 0 | 0,38 | 0,68 | 0,55 | 0,11 | hayır | 0,95 (8e-10) |
| prob 5 mm | direct+10us | S2_bone_minus19 | 18 | 0 | 0,11 | 0,050 | 2,1 | 0,014 | hayır | 0,22 (0.4) |
| prob 5 mm | direct+10us | S3_bone_minus28 | 18 | 0 | 0,15 | 0,068 | 2,1 | 0,015 | hayır | 0,47 (0.05) |
| prob 5 mm | direct+30us | R1 | 18 | 0 | 1,5 | 0,97 | 1,6 | 0,77 | hayır | -0,94 (1e-08) |
| prob 5 mm | direct+30us | S1_fat_1445 | 18 | 0 | 0,38 | 0,55 | 0,68 | 0,056 | hayır | 0,93 (2e-08) |
| prob 5 mm | direct+30us | S2_bone_minus19 | 18 | 0 | 0,066 | 0,052 | 1,3 | 0,024 | hayır | -0,30 (0.2) |
| prob 5 mm | direct+30us | S3_bone_minus28 | 18 | 0 | 0,066 | 0,081 | 0,82 | 0,026 | hayır | -0,024 (0.9) |
| prob 5 mm | full | R1 | 18 | 0 | 1,3 | 1,3 | 1,0 | 0,80 | hayır | 0,68 (0.002) |
| prob 5 mm | full | S1_fat_1445 | 18 | 0 | 0,075 | 0,76 | 0,098 | 0,075 | evet | 1,0 (0) |
| prob 5 mm | full | S2_bone_minus19 | 18 | 0 | 0,035 | 0,10 | 0,33 | 0,035 | evet | 0,0072 (1) |
| prob 5 mm | full | S3_bone_minus28 | 18 | 0 | 0,095 | 0,19 | 0,50 | 0,086 | hayır | -0,16 (0.5) |
| prob 10 mm | direct+10us | R1 | 12 | 5 | 1,3 | 1,3 | 1,0 | 0,85 | hayır | 0,60 (0.04) |
| prob 10 mm | direct+10us | S1_fat_1445 | 12 | 0 | 0,056 | 0,60 | 0,092 | 0,056 | evet | 1,0 (0) |
| prob 10 mm | direct+10us | S2_bone_minus19 | 12 | 0 | 0,057 | 0,030 | 1,9 | 0,017 | hayır | -0,035 (0.9) |
| prob 10 mm | direct+10us | S3_bone_minus28 | 12 | 0 | 0,087 | 0,035 | 2,5 | 0,017 | hayır | -0,31 (0.3) |
| prob 10 mm | direct+30us | R1 | 12 | 0 | 1,3 | 1,00 | 1,4 | 0,71 | hayır | -0,99 (1e-10) |
| prob 10 mm | direct+30us | S1_fat_1445 | 12 | 0 | 0,013 | 0,43 | 0,030 | 0,013 | evet | 1,0 (0) |
| prob 10 mm | direct+30us | S2_bone_minus19 | 12 | 0 | 0,013 | 0,058 | 0,23 | 0,013 | evet | 0,86 (0.0003) |
| prob 10 mm | direct+30us | S3_bone_minus28 | 12 | 0 | 0,019 | 0,096 | 0,19 | 0,019 | evet | 0,66 (0.02) |
| prob 10 mm | full | R1 | 12 | 0 | 1,0 | 1,0 | 0,97 | 0,81 | hayır | 0,83 (0.0008) |
| prob 10 mm | full | S1_fat_1445 | 12 | 0 | 0,38 | 0,69 | 0,55 | 0,38 | evet | 1,0 (0) |
| prob 10 mm | full | S2_bone_minus19 | 12 | 0 | 0,085 | 0,12 | 0,74 | 0,085 | evet | 0,50 (0.1) |
| prob 10 mm | full | S3_bone_minus28 | 12 | 0 | 0,16 | 0,21 | 0,77 | 0,16 | evet | 0,38 (0.2) |
| prob 20 mm | direct+10us | R1 | 4 | 2 | 1,2 | 1,6 | 0,74 | 1,0 | hayır | 0,60 (0.4) |
| prob 20 mm | direct+10us | S1_fat_1445 | 4 | 0 | 0,18 | 0,33 | 0,55 | 0,18 | evet | 1,0 (0) |
| prob 20 mm | direct+10us | S2_bone_minus19 | 4 | 0 | 0,087 | 0,064 | 1,4 | 0,025 | hayır | -1,0 (0) |
| prob 20 mm | direct+10us | S3_bone_minus28 | 4 | 0 | 0,14 | 0,11 | 1,3 | 0,050 | hayır | -0,80 (0.2) |
| prob 20 mm | direct+30us | R1 | 4 | 0 | 1,1 | 1,0 | 1,1 | 0,94 | hayır | -1,0 (0) |
| prob 20 mm | direct+30us | S1_fat_1445 | 4 | 0 | 0,12 | 0,22 | 0,51 | 0,12 | evet | 1,0 (0) |
| prob 20 mm | direct+30us | S2_bone_minus19 | 4 | 0 | 0,030 | 0,030 | 1,00 | 0,018 | hayır | 0,80 (0.2) |
| prob 20 mm | direct+30us | S3_bone_minus28 | 4 | 0 | 0,016 | 0,048 | 0,34 | 0,016 | evet | 1,0 (0) |
| prob 20 mm | full | R1 | 4 | 0 | 0,99 | 0,94 | 1,1 | 0,81 | hayır | -0,20 (0.8) |
| prob 20 mm | full | S1_fat_1445 | 4 | 0 | 0,41 | 0,55 | 0,75 | 0,41 | evet | 1,0 (0) |
| prob 20 mm | full | S2_bone_minus19 | 4 | 0 | 0,085 | 0,10 | 0,85 | 0,085 | evet | 1,0 (0) |
| prob 20 mm | full | S3_bone_minus28 | 4 | 0 | 0,17 | 0,20 | 0,85 | 0,17 | evet | 1,0 (0) |

## 4. CRB-en iyi konumun RMSE'si ve CRB-RMSE korelasyonu: RIDER-1332496276

Izgara kestiricisinin sapmasıyla. 'oran' = CRB-en iyi konumun RMSE'si / medyan RMSE. ρ = konumlar üzerinde CRB ile RMSE arasındaki Spearman korelasyonu.

| düzey | pencere | senaryo | konum | doymuş konum | CRB-en iyi RMSE (mm) | medyan RMSE (mm) | oran | en iyi RMSE (mm) | aynı konum | ρ (p) |
|---|---|---|---|---|---|---|---|---|---|---|
| tek dedektör | direct+10us | R1 | 215 | 215 | ≥ 2,5 | ≥ 3,3 | ≥ 0,75 | yok | yok | 0,67 (7e-29) |
| tek dedektör | direct+10us | S1_fat_1445 | 215 | 128 | 4,4 | ≥ 5,9 | ≥ 0,75 | 1,3 | hayır | 0,67 (1e-29) |
| tek dedektör | direct+10us | S2_bone_minus19 | 215 | 0 | 0,021 | 0,24 | 0,086 | 0,017 | hayır | 0,77 (1e-42) |
| tek dedektör | direct+10us | S3_bone_minus28 | 215 | 0 | 0,028 | 0,72 | 0,039 | 0,017 | hayır | 0,61 (2e-23) |
| tek dedektör | direct+30us | R1 | 215 | 208 | ≥ 2,4 | ≥ 3,2 | ≥ 0,76 | 1,4 | hayır | 0,69 (3e-31) |
| tek dedektör | direct+30us | S1_fat_1445 | 215 | 130 | 4,5 | ≥ 5,9 | ≥ 0,76 | 1,0 | hayır | 0,70 (5e-33) |
| tek dedektör | direct+30us | S2_bone_minus19 | 215 | 0 | 0,037 | 0,21 | 0,18 | 0,016 | hayır | 0,77 (2e-43) |
| tek dedektör | direct+30us | S3_bone_minus28 | 215 | 0 | 0,055 | 0,41 | 0,14 | 0,016 | hayır | 0,60 (1e-22) |
| tek dedektör | full | R1 | 215 | 215 | ≥ 2,3 | ≥ 2,8 | ≥ 0,81 | yok | yok | 0,67 (1e-29) |
| tek dedektör | full | S1_fat_1445 | 215 | 126 | 4,2 | ≥ 5,9 | ≥ 0,72 | 0,72 | hayır | 0,69 (1e-31) |
| tek dedektör | full | S2_bone_minus19 | 215 | 0 | 0,027 | 0,16 | 0,17 | 0,015 | hayır | 0,80 (2e-48) |
| tek dedektör | full | S3_bone_minus28 | 215 | 0 | 0,036 | 0,32 | 0,11 | 0,015 | hayır | 0,71 (1e-34) |
| prob 5 mm | direct+10us | R1 | 212 | 212 | ≥ 2,6 | ≥ 3,3 | ≥ 0,78 | yok | yok | 0,73 (1e-36) |
| prob 5 mm | direct+10us | S1_fat_1445 | 212 | 128 | 4,3 | ≥ 5,9 | ≥ 0,73 | 1,3 | hayır | 0,75 (8e-40) |
| prob 5 mm | direct+10us | S2_bone_minus19 | 212 | 0 | 0,021 | 0,24 | 0,089 | 0,017 | hayır | 0,80 (2e-49) |
| prob 5 mm | direct+10us | S3_bone_minus28 | 212 | 0 | 0,021 | 0,72 | 0,029 | 0,018 | hayır | 0,70 (9e-33) |
| prob 5 mm | direct+30us | R1 | 212 | 206 | ≥ 2,4 | ≥ 3,2 | ≥ 0,74 | 1,4 | hayır | 0,75 (5e-40) |
| prob 5 mm | direct+30us | S1_fat_1445 | 212 | 130 | 4,4 | ≥ 5,9 | ≥ 0,75 | 1,1 | hayır | 0,78 (9e-45) |
| prob 5 mm | direct+30us | S2_bone_minus19 | 212 | 0 | 0,037 | 0,22 | 0,17 | 0,017 | hayır | 0,81 (1e-50) |
| prob 5 mm | direct+30us | S3_bone_minus28 | 212 | 0 | 0,065 | 0,42 | 0,16 | 0,017 | hayır | 0,65 (7e-27) |
| prob 5 mm | full | R1 | 212 | 212 | ≥ 2,2 | ≥ 2,8 | ≥ 0,79 | yok | yok | 0,73 (4e-36) |
| prob 5 mm | full | S1_fat_1445 | 212 | 125 | 4,3 | ≥ 5,9 | ≥ 0,73 | 1,7 | hayır | 0,76 (1e-40) |
| prob 5 mm | full | S2_bone_minus19 | 212 | 0 | 0,016 | 0,16 | 0,100 | 0,016 | evet | 0,83 (5e-56) |
| prob 5 mm | full | S3_bone_minus28 | 212 | 0 | 0,016 | 0,31 | 0,051 | 0,016 | evet | 0,75 (6e-40) |
| prob 10 mm | direct+10us | R1 | 208 | 208 | ≥ 2,9 | ≥ 3,4 | ≥ 0,85 | yok | yok | 0,83 (3e-55) |
| prob 10 mm | direct+10us | S1_fat_1445 | 208 | 127 | 4,0 | ≥ 5,9 | ≥ 0,69 | 1,5 | hayır | 0,90 (1e-76) |
| prob 10 mm | direct+10us | S2_bone_minus19 | 208 | 0 | 0,020 | 0,23 | 0,088 | 0,019 | hayır | 0,80 (6e-47) |
| prob 10 mm | direct+10us | S3_bone_minus28 | 208 | 0 | 0,025 | 0,73 | 0,035 | 0,019 | hayır | 0,83 (2e-54) |
| prob 10 mm | direct+30us | R1 | 208 | 206 | ≥ 2,7 | ≥ 3,3 | ≥ 0,82 | 1,5 | hayır | 0,85 (5e-58) |
| prob 10 mm | direct+30us | S1_fat_1445 | 208 | 129 | 4,0 | ≥ 5,9 | ≥ 0,68 | 1,4 | hayır | 0,91 (6e-82) |
| prob 10 mm | direct+30us | S2_bone_minus19 | 208 | 0 | 0,020 | 0,20 | 0,097 | 0,019 | hayır | 0,81 (4e-49) |
| prob 10 mm | direct+30us | S3_bone_minus28 | 208 | 0 | 0,025 | 0,73 | 0,035 | 0,019 | hayır | 0,80 (9e-48) |
| prob 10 mm | full | R1 | 208 | 208 | ≥ 2,3 | ≥ 2,9 | ≥ 0,80 | yok | yok | 0,82 (2e-52) |
| prob 10 mm | full | S1_fat_1445 | 208 | 123 | 4,0 | ≥ 5,9 | ≥ 0,67 | 1,9 | hayır | 0,89 (6e-73) |
| prob 10 mm | full | S2_bone_minus19 | 208 | 0 | 0,022 | 0,14 | 0,16 | 0,018 | hayır | 0,90 (3e-74) |
| prob 10 mm | full | S3_bone_minus28 | 208 | 0 | 0,029 | 0,28 | 0,11 | 0,018 | hayır | 0,82 (3e-51) |
| prob 20 mm | direct+10us | R1 | 199 | 189 | ≥ 2,5 | ≥ 3,3 | ≥ 0,75 | 2,5 | hayır | 0,85 (4e-56) |
| prob 20 mm | direct+10us | S1_fat_1445 | 199 | 99 | 3,7 | 5,7 | 0,64 | 2,2 | hayır | 0,98 (2e-140) |
| prob 20 mm | direct+10us | S2_bone_minus19 | 199 | 0 | 0,029 | 0,12 | 0,23 | 0,026 | hayır | 0,67 (7e-27) |
| prob 20 mm | direct+10us | S3_bone_minus28 | 199 | 0 | 0,043 | 0,22 | 0,20 | 0,028 | hayır | 0,72 (1e-32) |
| prob 20 mm | direct+30us | R1 | 199 | 168 | ≥ 2,1 | ≥ 2,9 | ≥ 0,74 | 1,9 | hayır | 0,79 (6e-43) |
| prob 20 mm | direct+30us | S1_fat_1445 | 199 | 99 | 3,7 | 5,7 | 0,64 | 2,1 | hayır | 0,98 (3e-141) |
| prob 20 mm | direct+30us | S2_bone_minus19 | 199 | 0 | 0,028 | 0,11 | 0,25 | 0,024 | hayır | 0,63 (4e-23) |
| prob 20 mm | direct+30us | S3_bone_minus28 | 199 | 0 | 0,035 | 0,20 | 0,18 | 0,025 | hayır | 0,63 (2e-23) |
| prob 20 mm | full | R1 | 199 | 172 | ≥ 2,0 | ≥ 2,5 | ≥ 0,77 | 1,9 | hayır | 0,88 (5e-67) |
| prob 20 mm | full | S1_fat_1445 | 199 | 88 | 3,7 | 5,4 | 0,68 | 2,2 | hayır | 0,95 (4e-99) |
| prob 20 mm | full | S2_bone_minus19 | 199 | 0 | 0,022 | 0,088 | 0,26 | 0,022 | evet | 0,83 (2e-51) |
| prob 20 mm | full | S3_bone_minus28 | 199 | 0 | 0,027 | 0,16 | 0,17 | 0,023 | hayır | 0,79 (7e-44) |

## 4. CRB-en iyi konumun RMSE'si ve CRB-RMSE korelasyonu: RIDER-1532432635

Izgara kestiricisinin sapmasıyla. 'oran' = CRB-en iyi konumun RMSE'si / medyan RMSE. ρ = konumlar üzerinde CRB ile RMSE arasındaki Spearman korelasyonu.

| düzey | pencere | senaryo | konum | doymuş konum | CRB-en iyi RMSE (mm) | medyan RMSE (mm) | oran | en iyi RMSE (mm) | aynı konum | ρ (p) |
|---|---|---|---|---|---|---|---|---|---|---|
| tek dedektör | direct+10us | R1 | 241 | 237 | ≥ 2,1 | ≥ 3,2 | ≥ 0,68 | 3,5 | hayır | 0,68 (4e-34) |
| tek dedektör | direct+10us | S1_fat_1445 | 241 | 29 | 1,2 | 1,8 | 0,67 | 0,15 | hayır | 0,53 (4e-19) |
| tek dedektör | direct+10us | S2_bone_minus19 | 241 | 0 | 0,15 | 0,97 | 0,16 | 0,028 | hayır | 0,70 (7e-37) |
| tek dedektör | direct+10us | S3_bone_minus28 | 241 | 0 | 0,22 | 1,6 | 0,14 | 0,033 | hayır | 0,69 (7e-35) |
| tek dedektör | direct+30us | R1 | 241 | 196 | ≥ 2,0 | ≥ 2,7 | ≥ 0,73 | 1,4 | hayır | 0,27 (2e-05) |
| tek dedektör | direct+30us | S1_fat_1445 | 241 | 17 | 0,98 | 1,5 | 0,65 | 0,023 | hayır | 0,29 (4e-06) |
| tek dedektör | direct+30us | S2_bone_minus19 | 241 | 0 | 0,12 | 0,74 | 0,16 | 0,026 | hayır | 0,51 (4e-17) |
| tek dedektör | direct+30us | S3_bone_minus28 | 241 | 0 | 0,15 | 1,4 | 0,11 | 0,026 | hayır | 0,49 (3e-16) |
| tek dedektör | full | R1 | 241 | 175 | ≥ 1,8 | ≥ 2,5 | ≥ 0,74 | 1,1 | hayır | 0,47 (2e-14) |
| tek dedektör | full | S1_fat_1445 | 241 | 14 | 0,83 | 1,2 | 0,67 | 0,036 | hayır | 0,32 (5e-07) |
| tek dedektör | full | S2_bone_minus19 | 241 | 0 | 0,11 | 0,57 | 0,19 | 0,022 | hayır | 0,043 (0.5) |
| tek dedektör | full | S3_bone_minus28 | 241 | 0 | 0,13 | 1,0 | 0,13 | 0,027 | hayır | 0,11 (0.08) |
| prob 5 mm | direct+10us | R1 | 233 | 233 | ≥ 1,8 | ≥ 3,2 | ≥ 0,58 | yok | yok | 0,67 (3e-32) |
| prob 5 mm | direct+10us | S1_fat_1445 | 233 | 26 | 0,90 | 1,7 | 0,52 | 0,048 | hayır | 0,51 (7e-17) |
| prob 5 mm | direct+10us | S2_bone_minus19 | 233 | 0 | 0,70 | 0,98 | 0,71 | 0,028 | hayır | 0,69 (8e-35) |
| prob 5 mm | direct+10us | S3_bone_minus28 | 233 | 0 | 1,2 | 1,6 | 0,77 | 0,048 | hayır | 0,71 (1e-36) |
| prob 5 mm | direct+30us | R1 | 233 | 191 | ≥ 1,8 | ≥ 2,7 | ≥ 0,65 | 1,4 | hayır | 0,26 (7e-05) |
| prob 5 mm | direct+30us | S1_fat_1445 | 233 | 15 | 0,85 | 1,5 | 0,57 | 0,025 | hayır | 0,25 (0.0002) |
| prob 5 mm | direct+30us | S2_bone_minus19 | 233 | 0 | 0,67 | 0,76 | 0,88 | 0,026 | hayır | 0,46 (8e-14) |
| prob 5 mm | direct+30us | S3_bone_minus28 | 233 | 0 | 1,2 | 1,4 | 0,85 | 0,026 | hayır | 0,49 (2e-15) |
| prob 5 mm | full | R1 | 233 | 169 | ≥ 1,8 | ≥ 2,5 | ≥ 0,71 | 1,2 | hayır | 0,47 (3e-14) |
| prob 5 mm | full | S1_fat_1445 | 233 | 12 | 0,85 | 1,2 | 0,69 | 0,019 | hayır | 0,33 (2e-07) |
| prob 5 mm | full | S2_bone_minus19 | 233 | 0 | 0,22 | 0,56 | 0,39 | 0,020 | hayır | 0,0086 (0.9) |
| prob 5 mm | full | S3_bone_minus28 | 233 | 0 | 0,31 | 1,0 | 0,30 | 0,021 | hayır | 0,077 (0.2) |
| prob 10 mm | direct+10us | R1 | 223 | 223 | ≥ 1,8 | ≥ 3,1 | ≥ 0,58 | yok | yok | 0,67 (1e-30) |
| prob 10 mm | direct+10us | S1_fat_1445 | 223 | 21 | 0,98 | 1,7 | 0,56 | 0,067 | hayır | 0,47 (2e-13) |
| prob 10 mm | direct+10us | S2_bone_minus19 | 223 | 0 | 0,70 | 0,96 | 0,73 | 0,027 | hayır | 0,68 (1e-31) |
| prob 10 mm | direct+10us | S3_bone_minus28 | 223 | 0 | 1,3 | 1,6 | 0,83 | 0,018 | hayır | 0,72 (5e-37) |
| prob 10 mm | direct+30us | R1 | 223 | 191 | ≥ 1,7 | ≥ 2,7 | ≥ 0,64 | 1,5 | hayır | 0,28 (3e-05) |
| prob 10 mm | direct+30us | S1_fat_1445 | 223 | 11 | 0,91 | 1,5 | 0,59 | 0,093 | hayır | 0,14 (0.03) |
| prob 10 mm | direct+30us | S2_bone_minus19 | 223 | 0 | 0,70 | 0,71 | 0,99 | 0,025 | hayır | 0,42 (4e-11) |
| prob 10 mm | direct+30us | S3_bone_minus28 | 223 | 0 | 1,3 | 1,4 | 0,89 | 0,054 | hayır | 0,52 (1e-16) |
| prob 10 mm | full | R1 | 223 | 164 | ≥ 1,6 | ≥ 2,5 | ≥ 0,64 | 1,3 | hayır | 0,50 (3e-15) |
| prob 10 mm | full | S1_fat_1445 | 223 | 8 | 0,75 | 1,3 | 0,59 | 0,023 | hayır | 0,29 (1e-05) |
| prob 10 mm | full | S2_bone_minus19 | 223 | 0 | 0,67 | 0,52 | 1,3 | 0,019 | hayır | -0,043 (0.5) |
| prob 10 mm | full | S3_bone_minus28 | 223 | 0 | 1,1 | 0,97 | 1,2 | 0,043 | hayır | -0,027 (0.7) |
| prob 20 mm | direct+10us | R1 | 204 | 204 | ≥ 1,8 | ≥ 2,9 | ≥ 0,63 | yok | yok | 0,52 (9e-16) |
| prob 20 mm | direct+10us | S1_fat_1445 | 204 | 16 | 1,2 | 1,9 | 0,63 | 0,046 | hayır | 0,19 (0.006) |
| prob 20 mm | direct+10us | S2_bone_minus19 | 204 | 0 | 0,87 | 0,82 | 1,1 | 0,039 | hayır | 0,56 (3e-18) |
| prob 20 mm | direct+10us | S3_bone_minus28 | 204 | 0 | 1,5 | 1,5 | 0,97 | 0,035 | hayır | 0,62 (6e-23) |
| prob 20 mm | direct+30us | R1 | 204 | 185 | ≥ 1,8 | ≥ 2,7 | ≥ 0,64 | 1,5 | hayır | 0,28 (4e-05) |
| prob 20 mm | direct+30us | S1_fat_1445 | 204 | 6 | 1,1 | 1,7 | 0,64 | 0,12 | hayır | 0,090 (0.2) |
| prob 20 mm | direct+30us | S2_bone_minus19 | 204 | 0 | 0,83 | 0,66 | 1,3 | 0,018 | hayır | 0,017 (0.8) |
| prob 20 mm | direct+30us | S3_bone_minus28 | 204 | 0 | 1,4 | 1,2 | 1,1 | 0,020 | hayır | 0,11 (0.1) |
| prob 20 mm | full | R1 | 204 | 157 | ≥ 1,6 | ≥ 2,5 | ≥ 0,65 | 1,6 | hayır | 0,46 (3e-12) |
| prob 20 mm | full | S1_fat_1445 | 204 | 0 | 0,88 | 1,4 | 0,64 | 0,029 | hayır | 0,15 (0.03) |
| prob 20 mm | full | S2_bone_minus19 | 204 | 0 | 0,77 | 0,33 | 2,4 | 0,020 | hayır | -0,29 (3e-05) |
| prob 20 mm | full | S3_bone_minus28 | 204 | 0 | 1,3 | 0,71 | 1,8 | 0,020 | hayır | -0,23 (0.001) |

## 5. Süreler ve yeni hasta için koşu sayısı

Donanım: MacBook Pro (Mac15,11), Apple M3 Max, 14 çekirdek (10 performans + 4 verimlilik), 36 GB bellek. k-Wave: k-wave-python 0.6.2, macOS OpenMP ikili dosyası (kspaceFirstOrder-OMP), koşu başına 4 iş parçacığı. TOPAS: OpenTOPAS (/Applications/TOPAS/OpenTOPAS-install), koşu başına 10 iş parçacığı.

| koşu | ayar | süre (medyan) | aralık | not |
|---|---|---|---|---|
| 2B k-Wave ileri simülasyonu, ek hastalar, tek başına | 375×480 ve 360×480 ızgara, 5979 ve 6202 zaman adımı | 15,4 ile 15,9 s | 14,7 ile 19,0 s | Deney A koşuları (her hasta 91) |
| 2B k-Wave ileri simülasyonu, 3 hasta paralel | ana vaka 392×490, 6381 adım | 21,2 ile 23,1 s | 15,8 ile 25,4 s | v3 koşuları (hasta başına 42 ile 44) |
| 2B k-Wave ileri simülasyonu, TOPAS ile aynı anda | ana vaka | yaklaşık 54 s | 17,9 ile 109,8 s | Deney A ana vaka, TOPAS çalışırken |
| TOPAS, 1 milyon proton | 3B BT, tam doz | 317 ile 375 s (hasta başına) | 249 ile 1167 s | uzun koşular bilgisayar pildeyken |
| TOPAS, 30 bin proton (deneme koşusu) | enerji düzeltmesi | 59 s | 47 ile 76 s | 20 koşu |

Yeni bir hasta için v3 sonuçlarını üretmek gereken koşular (2B, tek demet açısı):

| adım | koşu sayısı | tahmini süre |
|---|---|---|
| TOPAS deneme koşusu (enerji düzeltmesi) | 1 | yaklaşık 1 dk |
| TOPAS şablonları, 1 milyon proton (E0, ±1, ±2, ±4, ±8 MeV) | 9 | yaklaşık 50 ile 60 dk |
| Akciğere düşen şablon atılırsa ek şablon (isteğe bağlı) | 1 ile 2 | her biri yaklaşık 6 dk |
| 2B k-Wave: nominal şablonlar + 33 gerçek harita (R1 30, S1 ile S3) | 42 | yaklaşık 11 ile 16 dk |
| v3 analizi (referans sapma, kontroller, indeks) | 1 | yaklaşık 20 dk |
| Prob analizi (w = 5, 10, 20 mm, Gauss-Newton) | 1 | yaklaşık 45 dk |
| Izgara taraması (bu rapor) | 1 | birkaç saniye (GN prob karşılaştırması hariç) |

Toplam: 10 ile 12 TOPAS koşusu ve 42 k-Wave koşusu, yaklaşık 2,5 ile 3 saat. Deney A (91 k-Wave koşusu, yaklaşık 25 dk) ve demet açısı deneyi (açı başına 1 deneme + 2 TOPAS koşusu ve 1 k-Wave koşusu, 16 açı için 48 TOPAS ve 16 k-Wave) bu sayıya dahil değildir.
