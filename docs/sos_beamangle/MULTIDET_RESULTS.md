# 1 dedektör ile 2 dedektörün karşılaştırılması (v3 izleri)

`experiments/sos_multidet_v1_report.py` tarafından `scratchpad/multidet_v1/summary.json` dosyasından üretildi (`experiments/sos_multidet_v1.py`). Yeni k-Wave ya da TOPAS koşusu yok. v3 ve gridsearch_v3 dosyalarının üzerine yazılmadı. Sayılar iki anlamlı basamağa yuvarlandı.

Hastalar: Hasta 1 = RIDER-1346917136, Hasta 2 = RIDER-1332496276, Hasta 3 = RIDER-1532432635, Hasta 4 = RIDER-3115188676.

## 1. Yöntem

- **Çiftler.** Kabul edilebilir dedektörlerden tüm çiftler. E0 Bragg tepesinden (planlanan demet hattı üzerinde, E0 dozunun tepe derinliği) bakınca iki dedektör arasındaki açı en az 15° olmalı. Çift sayısı 200000 üzerindeyse rastgele örnekleme yapılacaktı. Hiçbir hastada gerekmedi.
- **CRB.** CRB_çift = σ / sqrt(‖g_i‖² + ‖g_j‖²). Her terim v3'teki dt/dt_ref düzeltmesiyle ve her dedektörün kendi penceresinde hesaplanır.
- **Kestirici.** J(R) = ‖y_i − s_i(R)‖² + ‖y_j − s_j(R)‖². Her terim `sos_gridsearch_v3.grid_solve` ile, aynı ızgara (0,01 mm), aynı interpolasyon ve aynı doyma kuralıyla. Her dedektör kendi penceresini kullanır.
- **RMSE.** sqrt(sapma² + CRB²). R1 için sapma 30 çekilişin RMS'idir. En az bir çekilişi doymuş çift R1 için doymuş sayılır. En iyi RMSE yalnızca doymamışlar arasından seçilir. Medyan tüm konumlar (doymuşlar alt sınır değeriyle) üzerindendir. Konumların yarısından fazlası doymuşsa medyan '≥' ile işaretlidir. CRB-en iyi çift doymuşsa onun RMSE'si '≥' ile işaretlidir.
- **Kontrol.** Tek dedektör sonuçları bu kodda yeniden hesaplandı. CRB ve ızgara sapması `scratchpad/gridsearch_v3/<hasta>.json` ile birebir aynı (en büyük fark 0). En iyi, medyan ve CRB-en iyi RMSE, 48 hücrenin hepsinde `docs/sos_beamangle/gridsearch/summary.json` ve `scratchpad/gridsearch_v3/RIDER-3115188676_summary.json` ile aynı.

## 2. Adım 0: Bragg tepesinin demet hattından yana sapması

`topas_summary.json` içindeki `dryrun_lateral_offset_mm`, `sos_beamangle_2d.lateral_offset_mm` ile hesaplanır. Deneme koşusunun dozunda (30 bin proton, düzeltilmemiş WEPL enerjisi), Bragg tepesinin 30 mm ile 5 mm önündeki bölgede, demet hattına dik ±15 mm içinde dozla ağırlıklı yanal ağırlık merkezidir. Yani tepenin kendisini değil, tepeden önceki demet gövdesini ölçer ve son (E0) dozdan değil deneme dozundan gelir.

Burada E0 dozunda (1 milyon proton) ölçüldü: tepe derinliğinin ±2 mm'si içinde demet hattına dik doz profili, ±15 mm. İşaret: + yönü v = (u_sütun, −u_satır), 0° demette +satır (arka) yönüdür.

| hasta | E0 (MeV) | tepe derinliği (mm) | tepede ağırlık merkezi (mm) | tepede profil maksimumu (mm) | tepede profil FWHM (mm) | E0, tepe önü ağırlık merkezi (mm) | dryrun_lateral_offset_mm |
|---|---|---|---|---|---|---|---|
| Hasta 1 | 86,78 | -0,0022 | -0,065 | -0,30 | 7,3 | 0,036 | 0,049 |
| Hasta 2 | 81,32 | 0,55 | -0,45 | -1,7 | 6,7 | -0,17 | -0,12 |
| Hasta 3 | 99,40 | -0,15 | 0,022 | 0,066 | 7,5 | -0,030 | -0,011 |
| Hasta 4 | 91,51 | -0,14 | -0,16 | 0,12 | 6,6 | -0,13 | -0,15 |

Kaynak: `scratchpad/multidet_v1/<hasta>_lateral.json`. Tepe derinliği v3'teki `r_true_mm` ile aynıdır.

## 3. Çift sayıları ve süre

| hasta | kabul edilebilir dedektör | tüm çiftler | ≥ 15° çiftler | kullanılan | çifte giren dedektör | en büyük açı (°) | süre (s) |
|---|---|---|---|---|---|---|---|
| Hasta 1 | 21 | 210 | 15 | 15 | 10 | 18,8 | 1 |
| Hasta 2 | 215 | 23005 | 13504 | 13504 | 215 | 93,2 | 7 |
| Hasta 3 | 241 | 28920 | 24389 | 24389 | 241 | 180 | 9 |
| Hasta 4 | 451 | 101475 | 81050 | 81050 | 451 | 180 | 30 |

## 4. Ana tablo

(a) 1 dedektör, (b) 2 dedektör. Her hasta için en iyi RMSE (mm), medyan RMSE (mm) ve doymuş konum oranı.

| pencere | senaryo | satır | Hasta 1 en iyi | Hasta 1 medyan | Hasta 1 doymuş | Hasta 2 en iyi | Hasta 2 medyan | Hasta 2 doymuş | Hasta 3 en iyi | Hasta 3 medyan | Hasta 3 doymuş | Hasta 4 en iyi | Hasta 4 medyan | Hasta 4 doymuş |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| direct+10us | R1 | (a) | 0,89 | 1,6 | %29 | yok (hepsi doymuş) | ≥ 3,3 | %100 | 3,5 | ≥ 3,2 | %98 | 0,85 | ≥ 4,5 | %84 |
| direct+10us | R1 | (b) | 1,3 | 1,5 | %0 | yok (hepsi doymuş) | ≥ 2,7 | %100 | 2,2 | ≥ 2,8 | %100 | 0,50 | ≥ 3,8 | %88 |
| direct+10us | S1 | (a) | 0,036 | 0,61 | %0 | 1,3 | ≥ 5,9 | %60 | 0,15 | 1,8 | %12 | 2,2 | 7,8 | %2,9 |
| direct+10us | S1 | (b) | 0,036 | 0,26 | %0 | 1,5 | 5,4 | %26 | 0,018 | 1,6 | %4,5 | 0,013 | 6,9 | %6,5 |
| direct+10us | S2 | (a) | 0,014 | 0,058 | %0 | 0,017 | 0,24 | %0 | 0,028 | 0,97 | %0 | 0,025 | 0,83 | %0 |
| direct+10us | S2 | (b) | 0,086 | 0,13 | %0 | 0,012 | 0,080 | %0 | 0,010 | 0,71 | %0 | 0,013 | 1,0 | %0 |
| direct+10us | S3 | (a) | 0,015 | 0,11 | %0 | 0,017 | 0,72 | %0 | 0,033 | 1,6 | %0 | 0,056 | 1,4 | %1,3 |
| direct+10us | S3 | (b) | 0,15 | 0,19 | %0 | 0,012 | 0,15 | %0 | 0,010 | 1,3 | %0 | 0,013 | 1,7 | %0,21 |
| direct+30us | R1 | (a) | 0,79 | 0,99 | %0 | 1,4 | ≥ 3,2 | %97 | 1,4 | ≥ 2,7 | %81 | 0,89 | ≥ 4,0 | %82 |
| direct+30us | R1 | (b) | 1,3 | 1,4 | %0 | yok (hepsi doymuş) | ≥ 2,6 | %100 | 1,1 | ≥ 2,6 | %95 | 0,36 | ≥ 3,6 | %85 |
| direct+30us | S1 | (a) | 0,019 | 0,55 | %0 | 1,0 | ≥ 5,9 | %60 | 0,023 | 1,5 | %7,1 | 0,57 | 6,3 | %2,2 |
| direct+30us | S1 | (b) | 0,037 | 0,29 | %0 | 1,5 | 5,5 | %32 | 0,016 | 1,4 | %0,73 | 0,013 | 5,7 | %1,9 |
| direct+30us | S2 | (a) | 0,018 | 0,057 | %0 | 0,016 | 0,21 | %0 | 0,026 | 0,74 | %0 | 0,028 | 0,71 | %0 |
| direct+30us | S2 | (b) | 0,028 | 0,086 | %0 | 0,012 | 0,069 | %0 | 0,011 | 0,70 | %0 | 0,012 | 0,85 | %0 |
| direct+30us | S3 | (a) | 0,012 | 0,095 | %0 | 0,016 | 0,41 | %0 | 0,026 | 1,4 | %0 | 0,031 | 1,1 | %0,22 |
| direct+30us | S3 | (b) | 0,028 | 0,096 | %0 | 0,012 | 0,13 | %0 | 0,011 | 1,2 | %0 | 0,012 | 1,4 | %0,014 |
| full | R1 | (a) | 0,88 | 1,3 | %0 | yok (hepsi doymuş) | ≥ 2,8 | %100 | 1,1 | ≥ 2,5 | %73 | 0,93 | ≥ 4,0 | %78 |
| full | R1 | (b) | 1,1 | 1,3 | %0 | yok (hepsi doymuş) | ≥ 2,5 | %100 | 0,46 | ≥ 2,4 | %70 | 0,37 | ≥ 3,6 | %71 |
| full | S1 | (a) | 0,046 | 0,75 | %0 | 0,72 | ≥ 5,9 | %59 | 0,036 | 1,2 | %5,8 | 0,29 | 6,1 | %2,4 |
| full | S1 | (b) | 0,094 | 0,17 | %0 | 1,8 | 5,4 | %26 | 0,011 | 0,99 | %0 | 0,012 | 4,8 | %0,42 |
| full | S2 | (a) | 0,0084 | 0,086 | %0 | 0,015 | 0,16 | %0 | 0,022 | 0,57 | %0 | 0,028 | 0,57 | %0 |
| full | S2 | (b) | 0,0080 | 0,025 | %0 | 0,011 | 0,068 | %0 | 0,0093 | 0,47 | %0 | 0,012 | 0,70 | %0 |
| full | S3 | (a) | 0,045 | 0,15 | %0 | 0,015 | 0,32 | %0 | 0,027 | 1,0 | %0 | 0,028 | 0,86 | %0 |
| full | S3 | (b) | 0,045 | 0,065 | %0 | 0,011 | 0,12 | %0 | 0,0095 | 0,83 | %0 | 0,012 | 1,1 | %0 |

## 5. Hücre ayrıntısı

| hasta | pencere | senaryo | en iyi tek (mm) | en iyi çift (mm) | CRB-en iyi çift (mm) | CRB-en iyi çiftin CRB'si (mm) | medyan çift (mm) | doymuş çift |
|---|---|---|---|---|---|---|---|---|
| Hasta 1 | direct+10us | R1 | 0,89 | 1,3 | 1,5 | 0,0085 | 1,5 | %0 |
| Hasta 1 | direct+10us | S1 | 0,036 | 0,036 | 0,32 | 0,0085 | 0,26 | %0 |
| Hasta 1 | direct+10us | S2 | 0,014 | 0,086 | 0,13 | 0,0085 | 0,13 | %0 |
| Hasta 1 | direct+10us | S3 | 0,015 | 0,15 | 0,18 | 0,0085 | 0,19 | %0 |
| Hasta 1 | direct+30us | R1 | 0,79 | 1,3 | 1,5 | 0,0080 | 1,4 | %0 |
| Hasta 1 | direct+30us | S1 | 0,019 | 0,037 | 0,35 | 0,0080 | 0,29 | %0 |
| Hasta 1 | direct+30us | S2 | 0,018 | 0,028 | 0,086 | 0,0080 | 0,086 | %0 |
| Hasta 1 | direct+30us | S3 | 0,012 | 0,028 | 0,096 | 0,0080 | 0,096 | %0 |
| Hasta 1 | full | R1 | 0,88 | 1,1 | 1,3 | 0,0066 | 1,3 | %0 |
| Hasta 1 | full | S1 | 0,046 | 0,094 | 0,11 | 0,0066 | 0,17 | %0 |
| Hasta 1 | full | S2 | 0,0084 | 0,0080 | 0,016 | 0,0066 | 0,025 | %0 |
| Hasta 1 | full | S3 | 0,045 | 0,045 | 0,065 | 0,0066 | 0,065 | %0 |
| Hasta 2 | direct+10us | R1 | yok (hepsi doymuş) | yok (hepsi doymuş) | ≥ 2,6 | 0,012 | ≥ 2,7 | %100 |
| Hasta 2 | direct+10us | S1 | 1,3 | 1,5 | 4,9 | 0,012 | 5,4 | %26 |
| Hasta 2 | direct+10us | S2 | 0,017 | 0,012 | 0,012 | 0,012 | 0,080 | %0 |
| Hasta 2 | direct+10us | S3 | 0,017 | 0,012 | 0,026 | 0,012 | 0,15 | %0 |
| Hasta 2 | direct+30us | R1 | 1,4 | yok (hepsi doymuş) | ≥ 2,5 | 0,011 | ≥ 2,6 | %100 |
| Hasta 2 | direct+30us | S1 | 1,0 | 1,5 | 4,9 | 0,011 | 5,5 | %32 |
| Hasta 2 | direct+30us | S2 | 0,016 | 0,012 | 0,017 | 0,011 | 0,069 | %0 |
| Hasta 2 | direct+30us | S3 | 0,016 | 0,012 | 0,035 | 0,011 | 0,13 | %0 |
| Hasta 2 | full | R1 | yok (hepsi doymuş) | yok (hepsi doymuş) | ≥ 2,4 | 0,011 | ≥ 2,5 | %100 |
| Hasta 2 | full | S1 | 0,72 | 1,8 | 4,8 | 0,011 | 5,4 | %26 |
| Hasta 2 | full | S2 | 0,015 | 0,011 | 0,017 | 0,011 | 0,068 | %0 |
| Hasta 2 | full | S3 | 0,015 | 0,011 | 0,045 | 0,011 | 0,12 | %0 |
| Hasta 3 | direct+10us | R1 | 3,5 | 2,2 | ≥ 2,0 | 0,0090 | ≥ 2,8 | %100 |
| Hasta 3 | direct+10us | S1 | 0,15 | 0,018 | 1,0 | 0,0090 | 1,6 | %4,5 |
| Hasta 3 | direct+10us | S2 | 0,028 | 0,010 | 0,40 | 0,0090 | 0,71 | %0 |
| Hasta 3 | direct+10us | S3 | 0,033 | 0,010 | 0,69 | 0,0090 | 1,3 | %0 |
| Hasta 3 | direct+30us | R1 | 1,4 | 1,1 | ≥ 1,9 | 0,0087 | ≥ 2,6 | %95 |
| Hasta 3 | direct+30us | S1 | 0,023 | 0,016 | 0,90 | 0,0087 | 1,4 | %0,73 |
| Hasta 3 | direct+30us | S2 | 0,026 | 0,011 | 0,36 | 0,0087 | 0,70 | %0 |
| Hasta 3 | direct+30us | S3 | 0,026 | 0,011 | 0,61 | 0,0087 | 1,2 | %0 |
| Hasta 3 | full | R1 | 1,1 | 0,46 | ≥ 1,7 | 0,0083 | ≥ 2,4 | %70 |
| Hasta 3 | full | S1 | 0,036 | 0,011 | 0,76 | 0,0083 | 0,99 | %0 |
| Hasta 3 | full | S2 | 0,022 | 0,0093 | 0,32 | 0,0083 | 0,47 | %0 |
| Hasta 3 | full | S3 | 0,027 | 0,0095 | 0,53 | 0,0083 | 0,83 | %0 |
| Hasta 4 | direct+10us | R1 | 0,85 | 0,50 | ≥ 2,4 | 0,012 | ≥ 3,8 | %88 |
| Hasta 4 | direct+10us | S1 | 2,2 | 0,013 | 0,29 | 0,012 | 6,9 | %6,5 |
| Hasta 4 | direct+10us | S2 | 0,025 | 0,013 | 0,66 | 0,012 | 1,0 | %0 |
| Hasta 4 | direct+10us | S3 | 0,056 | 0,013 | 0,80 | 0,012 | 1,7 | %0,21 |
| Hasta 4 | direct+30us | R1 | 0,89 | 0,36 | 2,4 | 0,012 | ≥ 3,6 | %85 |
| Hasta 4 | direct+30us | S1 | 0,57 | 0,013 | 3,9 | 0,012 | 5,7 | %1,9 |
| Hasta 4 | direct+30us | S2 | 0,028 | 0,012 | 0,32 | 0,012 | 0,85 | %0 |
| Hasta 4 | direct+30us | S3 | 0,031 | 0,012 | 0,17 | 0,012 | 1,4 | %0,014 |
| Hasta 4 | full | R1 | 0,93 | 0,37 | 2,3 | 0,011 | ≥ 3,6 | %71 |
| Hasta 4 | full | S1 | 0,29 | 0,012 | 0,15 | 0,011 | 4,8 | %0,42 |
| Hasta 4 | full | S2 | 0,028 | 0,012 | 0,55 | 0,011 | 0,70 | %0 |
| Hasta 4 | full | S3 | 0,028 | 0,012 | 0,57 | 0,011 | 1,1 | %0 |

## 6. Okurken dikkat

- 'En iyi' değeri aday sayısı arttıkça iyimser olur: Hasta 4'te 451 tek dedektöre karşı 81050 çift vardır. Çift ile tek dedektörü adil karşılaştıran sayı medyandır. En iyi çift, ancak önceden seçilebilirse ulaşılabilir.
- Hasta 1'de 210 çiftin yalnızca 15'i 15° koşulunu sağlar. Dedektörler tepeden bakınca en fazla 19° yayılır ve 21 dedektörün yalnızca 10'u bir çifte girer. 12 hücrenin 7'sinde en iyi tek dedektör hiçbir uygun çiftte yoktur. Bu yüzden Hasta 1'de en iyi çift en iyi tek dedektörden kötü olabilir.
- 2B tek kesit, 0° demet, sapma yalnızca ses hızı hatasından. Sonuçlar kesinlik ve sapmayı birlikte içerir (RMSE), ama başka sapma kaynakları (kaynak şekli, 3B yayılım) yoktur.
