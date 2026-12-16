# Bulgular (ilk taslak)

Kaynaklar: `docs/sos_beamangle/SOS_UNCERTAINTY_SOURCES.md`, `docs/sos_beamangle/MISMATCH_RESULTS_v3.md` (`mismatch_v3/summary.json` üzerinden), `docs/sos_beamangle/PATIENT_DIFFERENCE.md` (`patient_difference/summary.json` üzerinden) ve `docs/sos_beamangle/APERTURE_RESULTS.md` (`aperture/summary.json` üzerinden). Sayılar iki anlamlı basamağa yuvarlanmıştır.

## 1. Simülasyonlarda kullanılan ses hızı belirsizliği

Her dokunun ses hızı (SoS), hastanın BT görüntüsünden oluşturulan akustik haritadan alınır. Bu haritaya nominal harita diyoruz. Menzil kestiricisi her zaman nominal haritayı kullanır. Ölçülen sinyal ise ikinci bir harita ile simüle edilir. Bu haritaya gerçek harita diyoruz. Gerçek harita nominal haritadan yalnızca ses hızında farklıdır. İki harita arasındaki fark ses hızı hatasıdır.

İki tür ses hızı hatasını ayrı tutuyoruz. Rastgele hata hastadan hastaya değişir. Sistematik hata her hastada aynıdır. Örneğin yanlış bir HU'dan ses hızına dönüşümü sistematik hata üretir. Tablo 1 literatürde bulunan değerleri gösterir. (b) türü, HU'dan ses hızına dönüşümün hatasıdır. (c) türü, hastalar ya da örnekler arasındaki değişimdir.

**Tablo 1.** Literatürde doku sınıfı başına ses hızı belirsizliği (SOS_UNCERTAINTY_SOURCES.md).

| doku | (c) türü yayılım | (b) türü dönüşüm hatası | kaynak |
|---|---|---|---|
| yumuşak doku | %3,6 (4 in vivo bölge, 2 gönüllü) | %0,1 ile %1,3 arası (tekil karşılaştırmalar) | Renaud 2018, Jones 2018 |
| yağ | bulunamadı | +%0,9 (tekil karşılaştırma) | Jones 2018 |
| kortikal kemik | %5,5 ya da %6,8 (ex vivo kafatası) | %6,3 (kafatası) ve −%28 (tekil karşılaştırma) | Pichardo 2011, Webb 2018, Jones 2018 |
| trabeküler kemik | %6,1 (ex vivo kafatası) | −%19 (tekil karşılaştırma) | Pichardo 2011, Jones 2018 |
| akciğer | bulunamadı | −%28 (tekil karşılaştırma) | Jones 2018 |

İki kaynakta yağın nominal ses hızı 1440 ve 1450 m/s'dir. Nominal harita ise yağa yumuşak doku değeri olan 1540 m/s'yi verir.

Bu değerlerden dört gerçek harita senaryosu oluşturduk. Tablo 2 bu senaryoları listeler.

**Tablo 2.** Gerçek harita senaryoları.

| etiket | tür | tanım |
|---|---|---|
| R1 | rastgele | 30 rastgele çekiliş. Her çekilişte her sınıfın ses hızı (1 + e) ile çarpılır. e, standart sapması σ olan normal dağılımdan çekilir. σ yumuşak doku için %3,6, yağ için %3,6 (kaynak yok, yumuşak doku ile aynı alındı), kortikal kemik için %6 ve trabeküler kemik için %6'dır. İki kemik sınıfı birbirinden bağımsız çekilir. Akciğer nominal ses hızında kalır. |
| S1 | sistematik | tüm yağ vokselleri 1540 m/s yerine 1445 m/s |
| S2 | sistematik | tüm kemik %19 daha yavaş |
| S3 | sistematik | tüm kemik %28 daha yavaş |

## 2. Menzil sapması ve Cramér-Rao sınırı

Aşağıdaki tüm sonuçlar düzeltilmiş akustik haritayı (v3, bölüm 7'de anlatılıyor) kullanır. Sonuçlar her hasta için tek bir BT kesitinde yapılan 2B simülasyonlardan gelir. Proton demeti 0° açıdadır. Üç hasta vardır: RIDER-1346917136 (ana vaka), RIDER-1332496276 ve RIDER-1532432635.

Dedektör, kesitteki deri üzerinde bir noktadır. Dedektörler deri boyunca 1 mm aralıklıdır. Bir dedektörün Bragg tepesine olan düz yolu, deriden itibaren ilk 1,5 mm dışında akciğer ya da hava içermiyorsa ve dedektör demetin giriş noktasından en az 20 mm uzaktaysa, dedektör kabul edilebilir sayılır. Üç hastanın kabul edilebilir dedektör sayısı 21, 215 ve 241'dir. Şekil 1 ana vakanın 3B görünümünü gösterir: deri, akciğerler, kemik, tümör, demet, çalışma kesiti ve CRB'ye göre renklendirilmiş dedektörler.

![Şekil 1](../../scratchpad/figures_3d/RIDER-1346917136_3d_front.png)

**Şekil 1.** Ana vaka RIDER-1346917136, önden 3B görünüm, v3 haritası. Bu şekil hasta anatomisi içerdiği için yalnızca yerel olarak tutulur.

Her kabul edilebilir dedektör için iki sayı hesaplıyoruz.

- Cramér-Rao sınırı (CRB), yalnızca ölçüm gürültüsünden kaynaklanan menzil kestiriminin olabilecek en küçük standart sapmasıdır. Kesinliği (precision) tanımlar.
- Referans sapma, sinyal gerçek haritadan geldiğinde gürültü olmadan kalan menzil hatasıdır. Doğrusal olmayan menzil kestiricisinin gürültüsüz bir kez çalıştırılmasının sonucudur. Doğruluğu (accuracy) tanımlar.

Üç zaman penceresi kullanıyoruz. Her pencere sıfır anında başlar. "Doğrudan varış + 10 µs" penceresi, doğrudan dalganın düz yol varış zamanından 10 µs sonra biter. "Doğrudan varış + 30 µs" penceresi bu zamandan 30 µs sonra biter. "Tüm kayıt" penceresi kaydın tamamını kullanır. Tablolarda bu pencereler kısaca direct+10us, direct+30us ve full olarak geçer.

Kestirici sinyali, menzili bilinen simüle edilmiş şablonlarla karşılaştırır. Şablonlarının kapsadığı aralığın dışında bir değer veremez. Bu aralığa şablon aralığı diyoruz. Kestirim şablon aralığının bir kenarında durursa, kestirime doymuş diyoruz. Doymuş bir sapma, gerçek sapma için yalnızca bir alt sınırdır. R1 için 30 çekilişteki sapmanın karesel ortalamasının karekökünü (RMS) kullanıyoruz. En az bir çekilişte doyma olan bir dedektör, R1 için doymuş sayılır.

CRB-en iyi dedektör, CRB'si en küçük olan kabul edilebilir dedektördür. Tablo 3 bu dedektördeki sapmayı CRB ile karşılaştırır.

**Tablo 3.** CRB-en iyi dedektördeki mutlak referans sapma (mm) ve parantez içinde sapma / CRB oranı. "≥" doymadan gelen alt sınırı gösterir.

| hasta | senaryo | direct+10us | direct+30us | full |
|---|---|---|---|---|
| RIDER-1346917136 | R1 (RMS) | 1,6 (182) | 1,6 (187) | 1,4 (194) |
| RIDER-1346917136 | S1 | 0,54 (60) | 0,54 (62) | 0,12 (16) |
| RIDER-1346917136 | S2 | 0,14 (15) | 0,10 (12) | 0,0031 (0,43) |
| RIDER-1346917136 | S3 | 0,18 (20) | 0,11 (13) | 0,045 (6,2) |
| RIDER-1332496276 | R1 (RMS) | ≥ 2,5 (≥ 156) | ≥ 2,4 (≥ 156) | ≥ 2,3 (≥ 156) |
| RIDER-1332496276 | S1 | 4,4 (282) | 4,5 (292) | 4,2 (287) |
| RIDER-1332496276 | S2 | 0,013 (0,83) | 0,031 (2,0) | 0,020 (1,3) |
| RIDER-1332496276 | S3 | 0,022 (1,4) | 0,055 (3,6) | 0,032 (2,2) |
| RIDER-1532432635 | R1 (RMS) | ≥ 2,1 (≥ 169) | ≥ 2,0 (≥ 166) | ≥ 1,8 (≥ 158) |
| RIDER-1532432635 | S1 | 1,2 (93) | 0,98 (81) | 0,83 (73) |
| RIDER-1532432635 | S2 | 0,16 (12) | 0,12 (9,9) | 0,11 (9,7) |
| RIDER-1532432635 | S3 | 0,22 (18) | 0,15 (12) | 0,13 (11) |

CRB-en iyi dedektördeki CRB, ana vakada 0,0073 ile 0,0090 mm, RIDER-1332496276'da 0,015 ile 0,016 mm ve RIDER-1532432635'te 0,011 ile 0,013 mm arasındadır.

Rastgele senaryo R1'de, CRB-en iyi dedektördeki sapma tüm hastalarda ve pencerelerde CRB'nin 156 ile 194 katıdır. S1'de oran 16 ile 292 arasındadır. Kemik senaryoları S2 ve S3'te oran daha küçüktür. Ana vakada ve RIDER-1532432635'te 0,43 ile 20 arasındadır. RIDER-1332496276'da 0,83 ile 3,6 arasındadır.

## 3. Demet açısı

Bu deney yalnızca ana vakada yapıldı. Demet açısı 15° aralıklarla 24 değer aldı. Demetin hasta masasından ya da konumlandırma yastığından geçtiği 8 açı (45° ile 150° arası) çıkarıldı. Geriye 16 açı kaldı. Her açı için doğrulanabilirliği, o açıdaki kabul edilebilir dedektörler arasındaki en küçük CRB olarak tanımlıyoruz. Giriş noktasına olan en küçük uzaklık 20 mm'dir. Bu deney yalnızca kesinliği ölçer. Sapma hesaplanmadı. Sonuçlar düzeltilmiş haritayla (v3) elde edildi ve mevcut TOPAS dozları yeniden kullanıldı.

**Tablo 4.** Ana vaka, demet açısına göre doğrulanabilirlik (en küçük CRB, mm), v3 haritası.

| açı | kabul edilebilir dedektör | direct+10us | direct+30us | full |
|---|---|---|---|---|
| 0° | 21 | 0,0090 | 0,0086 | 0,0073 |
| 15° | 7 | 0,019 | 0,015 | 0,011 |
| 30° | 18 | 0,0072 | 0,0070 | 0,0065 |
| 165° | 48 | 0,066 | 0,062 | 0,044 |
| 180° | 47 | 0,029 | 0,028 | 0,023 |
| 195° | 46 | 0,039 | 0,036 | 0,032 |
| 210° | 48 | 0,040 | 0,036 | 0,033 |
| 225° | 47 | 0,027 | 0,025 | 0,023 |
| 240° | 46 | 0,019 | 0,017 | 0,016 |
| 255° | 46 | 0,013 | 0,012 | 0,011 |
| 270° | 47 | 0,016 | 0,014 | 0,012 |
| 285° | 46 | 0,017 | 0,015 | 0,012 |
| 300° | 46 | 0,016 | 0,015 | 0,013 |
| 315° | 48 | 0,012 | 0,012 | 0,010 |
| 330° | 46 | 0,011 | 0,011 | 0,0090 |
| 345° | 37 | 0,010 | 0,010 | 0,0086 |

Üç pencerenin hepsinde en iyi açı 30°, en kötü açı 165°'dir. En kötü açının CRB'si en iyi açınınkinin doğrudan varış + 10 µs penceresinde 9,2, doğrudan varış + 30 µs penceresinde 8,9 ve tüm kayıt penceresinde 6,8 katıdır. Eski haritayla bu oranlar 20, 14 ve 9,5 idi. En iyi ve en kötü açı harita düzeltmesiyle değişmedi. 16 açının CRB medyanı üç pencerede 0,017, 0,015 ve 0,012 mm'dir.

## 4. CRB-en iyi dedektör ile RMSE-en iyi dedektör

Bir dedektörün karesel ortalama hatası (RMSE), sapmayı ve gürültüyü birleştirir: RMSE = sqrt(sapma² + CRB²). RMSE-en iyi dedektör, RMSE'si en küçük olan dedektördür. Doymuş dedektörler RMSE-en iyi seçilemez, çünkü sapmaları yalnızca bir alt sınırdır. Pişmanlık (regret), CRB-en iyi dedektördeki RMSE'nin en iyi RMSE'ye bölümünden 1 çıkarılarak bulunur. Pişmanlığın 1 olması, CRB'ye göre seçimin RMSE'yi iki katına çıkardığı anlamına gelir. CRB-en iyi dedektör doymuşsa, pişmanlığı bir alt sınırdır.

Her hastanın 12 hücresi vardır: 3 pencere çarpı 4 senaryo (R1 RMS, S1, S2, S3).

### 4.1 Tek dedektör

**Tablo 5.** Tek dedektör. CRB-en iyi dedektörün aynı zamanda RMSE-en iyi dedektör olduğu hücre sayısı.

| hasta | hücre | aynı dedektör | RMSE-en iyi yok (hepsi doymuş) | CRB-en iyi doymuş | pişmanlık aralığı |
|---|---|---|---|---|---|
| RIDER-1346917136 | 12 | 2 | 0 | 0 | 0 ile 29 |
| RIDER-1332496276 | 12 | 0 | 1 | 3 | 0,21 ile 5,2 |
| RIDER-1532432635 | 12 | 0 | 0 | 3 | 0,19 ile 41 |

Üç hastada toplam 36 hücrenin 2'sinde CRB-en iyi dedektör aynı zamanda RMSE-en iyi dedektördür. Bu iki hücrenin ikisi de ana vakada, tüm kayıt penceresinde, S2 ve S3 içindir.

### 4.2 Sonlu prob

Gerçek bir prob nokta değildir. w genişliğindeki bir probu, deri boyunca ±w/2 içindeki tüm dedektörlerin sinyallerinin ortalaması olarak modelledik. Bir prob konumu, tüm dedektörleri kabul edilebilir ise sayılır. Prob gürültüsü tek bir dönüştürücünün gürültüsüdür. Zaman penceresi, merkez dedektördeki doğrudan varış zamanını kullanır. İki prob en az bir ortak dedektör paylaşıyorsa örtüşür. İki prob arasındaki uzaklık, merkez dedektörleri arasındaki düz çizgi uzaklığıdır.

**Tablo 6.** Kabul edilebilir prob konumu sayısı.

| hasta | tek dedektör | w = 5 mm | w = 10 mm | w = 20 mm |
|---|---|---|---|---|
| RIDER-1346917136 | 21 | 18 | 12 | 4 |
| RIDER-1332496276 | 215 | 212 | 208 | 199 |
| RIDER-1532432635 | 241 | 233 | 223 | 204 |

**Tablo 7.** CRB-en iyi ve RMSE-en iyi probun örtüşmediği hücre sayısı (12 hücreden). Tek dedektör için bu sayı, dedektörlerin farklı olduğu hücre sayısıdır.

| hasta | tek dedektör | w = 5 mm | w = 10 mm | w = 20 mm |
|---|---|---|---|---|
| RIDER-1346917136 | 10 | 7 | 1 | 0 |
| RIDER-1332496276 | 11 | 8 | 6 | 4 |
| RIDER-1532432635 | 12 | 12 | 12 | 12 |

**Tablo 8.** CRB-en iyi ve RMSE-en iyi prob arasındaki uzaklık (iki probun farklı olduğu hücrelerde) ve pişmanlık (RMSE-en iyi probun bulunduğu hücrelerde).

| hasta | w (mm) | uzaklık en küçük ile en büyük (mm) | uzaklık medyanı (mm) | pişmanlık medyanı | en büyük pişmanlık |
|---|---|---|---|---|---|
| RIDER-1532432635 | 5 | 37 ile 140 | 86 | 21 | 47 |
| RIDER-1532432635 | 10 | 35 ile 120 | 100 | 24 | 70 |
| RIDER-1532432635 | 20 | 31 ile 120 | 100 | 27 | 73 |
| RIDER-1332496276 | 5 | 8,7 ile 140 | 30 | 1,1 | 7,4 |
| RIDER-1332496276 | 10 | 7,0 ile 44 | 12 | 0,53 | 1,8 |
| RIDER-1332496276 | 20 | 2,6 ile 27 | 13 | 0,09 | 0,68 |
| RIDER-1346917136 | 5 | 1,5 ile 17 | 4,7 | 1,7 | 9,7 |
| RIDER-1346917136 | 10 | 1,5 ile 11 | 4,3 | 0 | 4,3 |
| RIDER-1346917136 | 20 | 1,0 ile 2,8 | 2,8 | 0 | 2,0 |

RIDER-1532432635'te iki en iyi prob hiçbir genişlikte örtüşmez (Şekil 3). Şekil 2 bu hastada w = 10 mm için CRB ve RMSE değerlerini deri boyunca gösterir. Aralarındaki uzaklık 31 ile 140 mm arasındadır. RIDER-1332496276'da örtüşmeyen hücre sayısı, w 5 mm'den 20 mm'ye çıkınca 8'den 4'e düşer. Bu iki hastada her genişlikte 3 hücrede CRB-en iyi prob doymuştur. Bu hücrelerde pişmanlık bir alt sınırdır. RIDER-1332496276'da w = 5 ve 10 mm için 2 hücrede RMSE-en iyi prob yoktur, çünkü tüm problar doymuştur.

![Şekil 2](figures/sekil2_RIDER-1532432635_w10_crb_rmse.png)

**Şekil 2.** RIDER-1532432635, w = 10 mm prob. Deri boyunca CRB ile R1 ve S1 için RMSE, üç pencerede. Elmas CRB-en iyi probu, daireler RMSE-en iyi probları gösterir. × işaretli problar doymuştur ve sapmaları bir alt sınırdır.

![Şekil 3](figures/sekil3_ortusmeyen_hucreler.png)

**Şekil 3.** CRB-en iyi ve RMSE-en iyi probun örtüşmediği hücre sayısı (12 hücreden), prob genişliğine göre, üç hasta.

Ana vaka dar bir penceredir. 21 kabul edilebilir dedektörü 1 mm aralıklıdır. Bu nedenle derinin kabul edilebilir bölümü yaklaşık 20 mm uzunluğundadır. 20 mm'lik bir prob yalnızca 4 konuma sığar ve her konum 21 dedektörün 18 ya da 19'unu kapsar. Bu probların herhangi ikisi örtüşür. Ana vakada örtüşmeyen hücre sayısının düşmesi bu küçük alandan kaynaklanır. CRB-en iyi ve RMSE-en iyi konumların aynı olduğunu göstermez.

## 5. RIDER-1332496276 neden farklı

RIDER-1332496276, S1'de diğer iki hastadan daha fazla doyar. S1'de 215 dedektörün 126 ile 130'u doyar. RIDER-1532432635'te bu sayı 241'de 14 ile 27, ana vakada ise 21'de 0'dır. R1'de doymuş çözüm sayısı RIDER-1332496276'da 6450'de 491 ile 567, RIDER-1532432635'te 7230'da 526 ile 819'dur. RIDER-1332496276'da bu doymalar neredeyse her dedektörde görülür.

**Akustik yoldaki yağ.** Bragg tepesinden her kabul edilebilir dedektöre giden düz yolda, deriden itibaren 1,5 mm'lik bölge dışında, her doku sınıfının uzunluğunu ölçtük (Tablo 9).

**Tablo 9.** Kabul edilebilir dedektörler üzerinden sınıf başına yol uzunluğu medyanı ve beklenen zaman hatası.

| hasta | yağ (mm) | yumuşak doku (mm) | R1 beklenen menzil hatası, medyan (mm) | S1 zaman hatasının menzil karşılığı, medyan (mm) |
|---|---|---|---|---|
| RIDER-1346917136 | 8,4 | 46 | 1,7 | 0,55 |
| RIDER-1332496276 | 83 | 35 | 3,2 | 5,5 |
| RIDER-1532432635 | 17 | 57 | 2,2 | 1,1 |

R1 beklenen hatası, yol üzerindeki sınıflar için seyahat süresinin standart sapmasıdır: sqrt(Σ (σ × sınıftaki yol süresi)²). Bu süre, Bragg tepesindeki ses hızı (1540 m/s) ile çarpılarak menzile çevrilir. S1 hatası, 1445 m/s'deki yağdan geçişin getirdiği ek süredir ve aynı şekilde çevrilir. Bu çevirme kaba bir tahmindir. Kestiricinin bir parçası değildir.

**Akciğer penceresi.** RIDER-1332496276'nın demet ekseninde akciğer, Bragg tepesinden 7,3 mm önce başlar. Doz tepesi akciğere düşen şablonlar akustik kaynağı hareket ettirmez. Bu nedenle bu şablonlar çıkarıldı. Bu hastanın şablon aralığı bu yüzden −5,9 ile +9,7 mm arasındadır. Şablon aralığı ana vakada −9,3 ile +9,8 mm, RIDER-1532432635'te −10 ile +5,4 mm arasındadır. RIDER-1332496276'nın dedektörlerinin %57'sinde R1 beklenen hatasının iki katı, şablon aralığının negatif kenarına olan uzaklıktan büyüktür. S1'de beklenen hata tek başına dedektörlerin %37'sinde bu uzaklıktan büyüktür. Diğer iki hastada iki sayı da %0'dır.

**Yağ hatası kapalı testi.** RIDER-1332496276 için R1'i aynı 30 çekilişle tekrarladık, ancak yağ hatasını 0 yaptık. Diğer tüm sınıflar kendi çekilişlerini korudu (Tablo 10).

**Tablo 10.** RIDER-1332496276, yağ hatası açık ve kapalı R1.

| pencere | doymuş çözüm, normal | doymuş çözüm, yağ hatası 0 | doymuş çekilişi olan dedektör, normal | aynısı, yağ hatası 0 | RMS sapma medyanı, normal (mm) | RMS sapma medyanı, yağ hatası 0 (mm) |
|---|---|---|---|---|---|---|
| direct+10us | 499 | 43 | 215 | 43 | 3,3 | 1,6 |
| direct+30us | 567 | 83 | 207 | 83 | 3,2 | 1,5 |
| full | 491 | 137 | 214 | 108 | 2,8 | 1,6 |

Her pencerede 6450 çözüm vardır. Yağ hatası olmadan doymuş çözüm sayısı %72 ile %91 arasında azalır. Kalan doymuş çözümlerin hepsi şablon aralığının negatif kenarındadır.

## 6. Olumsuz sonuç: seyahat süresi indeksi sapmayı tutarlı biçimde öngörmüyor

Bir dedektörün sapmasının dalga simülasyonu olmadan, yalnızca BT'den öngörülüp öngörülemeyeceğini test ettik. Bir dedektörün seyahat süresi indeksi, ses hızı hatasının Bragg tepesinden dedektöre varış süresinde yaptığı değişimdir. Kırılmalı ışın indeksi, nominal ve gerçek haritada hızlı ilerleme (fast marching) çözücüsü ile hesaplanan ilk varış sürelerini kullanır. Düz ışın indeksi, ses hızı hatasını düz çizgi boyunca toplar. Her indeksi sapma ile Spearman sıra korelasyonu ρ ile karşılaştırdık. ρ = 1, indeksin dedektörleri sapma ile tam olarak aynı sırada dizdiği anlamına gelir. ρ = 0, hiçbir sıralama ilişkisi olmadığı anlamına gelir.

**Tablo 11.** 30 R1 çekilişi üzerinden RMS sapma ile RMS indeks arasındaki Spearman ρ (tüm kabul edilebilir dedektörler) ve işaretli sapma ile işaretli kırılmalı ışın indeksi arasındaki çekiliş başına ρ'nun medyanı.

| hasta | pencere | kırılmalı ışın ρ | düz ışın ρ | çekiliş başına işaretli ρ, medyan (en küçük ile en büyük) |
|---|---|---|---|---|
| RIDER-1346917136 | direct+10us | 0,55 | 0,58 | −0,52 (−0,97 ile 0,97) |
| RIDER-1346917136 | direct+30us | −0,85 | −0,82 | −0,45 (−0,97 ile 0,97) |
| RIDER-1346917136 | full | 0,50 | 0,54 | −0,61 (−0,97 ile 0,97) |
| RIDER-1332496276 | direct+10us | 0,94 | 0,94 | −0,69 (−0,99 ile 0,08) |
| RIDER-1332496276 | direct+30us | 0,95 | 0,95 | −0,59 (−0,99 ile 0,26) |
| RIDER-1332496276 | full | 0,94 | 0,94 | −0,60 (−0,96 ile 0,22) |
| RIDER-1532432635 | direct+10us | 0,52 | 0,53 | 0,25 (−0,90 ile 0,51) |
| RIDER-1532432635 | direct+30us | 0,43 | 0,44 | 0,20 (−0,45 ile 0,45) |
| RIDER-1532432635 | full | 0,46 | 0,47 | 0,24 (−0,55 ile 0,50) |

RMS sapma için ρ, −0,85 ile 0,95 arasında değişir. Ana vakada işareti pencereden pencereye değişir. RIDER-1332496276'da ρ 0,94 ile 0,95'tir. Ancak bu hastada neredeyse her dedektörün en az bir doymuş çekilişi vardır ve bu çekilişlerin sapması şablon aralığının kenarına eşitlenmiştir. Bu nedenle bu yüksek ρ değeri güvenilir değildir. İşaretli sapmanın çekiliş başına ρ değeri −0,99 ile 0,97 arasında yayılır ve medyanının işareti hastadan hastaya değişir. Kırılmalı ışın ve düz ışın indeksleri birbirinden en fazla 0,04 farklı ρ verir. Yani kırılmayı hesaba katmak sonucu değiştirmedi. İndeks, hastalar arasında sapmanın güvenilir bir öngörücüsü değildir.

## 7. Kestirici kontrolü

Bölüm 2'den 6'ya kadar olan sapmalar Gauss-Newton (GN) kestiricisiyle hesaplandı. GN, R = 0'dan başlar ve J(R) = ||y − s(R)||² fonksiyonunun en yakın yerel minimumunda durur. Burada y ölçülen sinyal, s(R) ise R menzilindeki şablon sinyalidir. Bu bölüm iki kontrol yapar. Birincisi ızgara taramasıdır. J(R), şablon aralığının tamamında 0,01 mm adımlarla hesaplanır ve en küçük değer alınır. s(R) için GN ile aynı interpolasyon kullanılır: en yakın şablonun çevresindeki 3 şablonla Lagrange interpolasyonu. İkincisi genlik kestiricisidir. Bu kestirici ||y − a·s(R)||² değerini R ve a üzerinden küçültür. a, her R için kapalı formda a = yᵀs / sᵀs olarak bulunur ve kısıtlanmaz. Kontroller 3 hasta, 4 senaryo ve 3 pencere için, hem tek dedektörlerde hem w = 5, 10 ve 20 mm problarda yapıldı. Yeni dalga simülasyonu gerekmedi. Doyma kuralı bölüm 2'deki ile aynıdır. Bir J(R) eğrisinde yerel minimum sayılırken yalnızca belirginliği J aralığının en az %1'i olan minimumlar sayıldı.

### 7.1 Izgara taraması ile Gauss-Newton

**Tablo 12.** Izgara taraması ile GN arasındaki fark. "Çözüm", bir konumda bir senaryo çekilişi ile bir pencerenin birleşimidir. Fark medyanı, iki kestiricinin de doymadığı çözümler üzerinden hücre medyanlarının medyanıdır.

| hasta | düzey | çözüm | fark medyanı (mm) | fark > 0,05 mm | en büyük fark (mm) | birden fazla yerel minimum |
|---|---|---|---|---|---|---|
| RIDER-1346917136 | tek dedektör | 2079 | 0,0025 | %5,6 | 5,0 | %7,3 |
| RIDER-1346917136 | prob 5 mm | 1782 | 0,0028 | %5,1 | 3,6 | %6,7 |
| RIDER-1346917136 | prob 10 mm | 1188 | 0,0027 | %5,1 | 4,7 | %5,8 |
| RIDER-1346917136 | prob 20 mm | 396 | 0,0031 | %6,3 | 3,0 | %6,1 |
| RIDER-1332496276 | tek dedektör | 21285 | 0,0028 | %6,5 | 2,1 | %68 |
| RIDER-1332496276 | prob 5 mm | 20988 | 0,0027 | %6,4 | 2,0 | %69 |
| RIDER-1332496276 | prob 10 mm | 20592 | 0,0027 | %7,8 | 2,7 | %71 |
| RIDER-1332496276 | prob 20 mm | 19701 | 0,0029 | %8,3 | 9,5 | %73 |
| RIDER-1532432635 | tek dedektör | 23859 | 0,0028 | %9,3 | 14 | %13 |
| RIDER-1532432635 | prob 5 mm | 23067 | 0,0028 | %9,2 | 14 | %12 |
| RIDER-1532432635 | prob 10 mm | 22077 | 0,0028 | %8,7 | 14 | %11 |
| RIDER-1532432635 | prob 20 mm | 20196 | 0,0027 | %8,8 | 15 | %8,2 |

İki kestirici çoğu çözümde aynı sonucu verir. Hücre medyanları 0,0014 ile 0,14 mm arasındadır. 144 hücrenin 140'ında medyan 0,01 mm'lik ızgara adımından küçüktür. Farkın 0,05 mm'yi geçtiği çözümler tüm çözümlerin %8,1'idir. En büyük fark 15 mm'dir. Bu farklar J(R) eğrisinin birden fazla yerel minimumu olduğu yerlerde ortaya çıkar. Böyle bir eğride GN en yakın minimumda durur. Izgara taraması en derin minimumu bulur. Tüm çözümlerin %39'unda J(R) eğrisinin birden fazla yerel minimumu vardır.

Şekil 4, ana vakanın CRB-en iyi dedektöründe nominal sinyali ve bir R1 çekilişinin sinyalini gösterir. Şekil 5, aynı dedektör ve çekiliş için J(R) eğrisini gösterir. Bu örnekte eğrinin tek bir belirgin minimumu vardır ve iki kestirici aynı sonucu verir.

![Şekil 4](figures/sekil4d_sinyal_karsilastirma.png)

**Şekil 4.** RIDER-1346917136, CRB-en iyi dedektör (201). Nominal haritadan gelen sinyal ile R1 çekiliş 0'ın sinyali. Dikey çizgiler doğrudan varışı ve doğrudan varış + 10 µs penceresinin sonunu gösterir. 13 µs civarındaki ilk tepe, dedektöre yakın giriş dozundan gelir.

![Şekil 5](figures/sekil4e_J_egrisi.png)

**Şekil 5.** Aynı dedektör ve çekiliş için J(R) eğrisi, doğrudan varış + 10 µs penceresi. Gri çizgiler şablon konumlarını gösterir.

### 7.2 Genlik kestiricisi

**Tablo 13.** Genlik kestiricisinin sapması ile ızgara kestiricisinin sapması arasındaki fark (ikisinin de doymadığı çözümler) ve a değerleri.

| hasta | düzey | fark medyanı (mm) | fark > 0,05 mm | en büyük fark (mm) | negatif a | a hücre medyanları |
|---|---|---|---|---|---|---|
| RIDER-1346917136 | tek dedektör | 0,075 | %69 | 16 | 0 | 0,96 ile 1,1 |
| RIDER-1346917136 | prob 5 mm | 0,087 | %70 | 16 | 0 | 0,96 ile 1,1 |
| RIDER-1346917136 | prob 10 mm | 0,087 | %71 | 14 | 0 | 0,96 ile 1,1 |
| RIDER-1346917136 | prob 20 mm | 0,12 | %74 | 11 | 0 | 0,96 ile 1,1 |
| RIDER-1332496276 | tek dedektör | 0,035 | %50 | 15 | 540 | 0,91 ile 1,0 |
| RIDER-1332496276 | prob 5 mm | 0,045 | %54 | 15 | 523 | 0,91 ile 1,0 |
| RIDER-1332496276 | prob 10 mm | 0,097 | %65 | 11 | 461 | 0,94 ile 1,1 |
| RIDER-1332496276 | prob 20 mm | 0,18 | %79 | 13 | 360 | 0,93 ile 1,4 |
| RIDER-1532432635 | tek dedektör | 0,085 | %49 | 14 | 67 | 0,95 ile 1,00 |
| RIDER-1532432635 | prob 5 mm | 0,077 | %49 | 14 | 60 | 0,95 ile 1,0 |
| RIDER-1532432635 | prob 10 mm | 0,070 | %47 | 14 | 51 | 0,96 ile 1,0 |
| RIDER-1532432635 | prob 20 mm | 0,060 | %46 | 15 | 35 | 0,96 ile 1,0 |

Genliğin serbest bırakılması sapmayı değiştirir. Hücre medyanları 0,0050 ile 1,7 mm arasındadır. Düzey ve hasta başına çözümlerin %46 ile %79'unda fark 0,05 mm'yi geçer. En büyük fark 16 mm'dir. a çoğunlukla 1'e yakındır. Negatif a ana vakada 0, RIDER-1532432635'te 213 ve RIDER-1332496276'da 1884 çözümde çıkar.

### 7.3 CRB ile RMSE arasındaki ilişki

Bu bölüm ızgara kestiricisinin sapmasını kullanır. Her hücrede iki sayı hesapladık. Birincisi, CRB-en iyi dedektörün RMSE'sinin kabul edilebilir dedektörlerin medyan RMSE'sine oranıdır. Oran 1'den küçükse CRB'ye göre seçilen dedektör tipik bir dedektörden daha iyidir. İkincisi, dedektörler üzerinde CRB ile RMSE arasındaki Spearman ρ'dur. Dedektörlerin yarısından fazlası doymuşsa medyan RMSE "≥" ile işaretlidir. CRB-en iyi dedektör doymuşsa onun RMSE'si de "≥" ile işaretlidir.

**Tablo 14.** Tek dedektör. CRB-en iyi dedektörün RMSE'si, medyan RMSE, oran ve CRB ile RMSE arasındaki Spearman ρ.

| hasta | pencere | senaryo | doymuş dedektör | CRB-en iyi RMSE (mm) | medyan RMSE (mm) | oran | ρ |
|---|---|---|---|---|---|---|---|
| RIDER-1346917136 | direct+10us | R1 | 6 / 21 | 1,6 | 1,6 | 1,0 | 0,71 |
| RIDER-1346917136 | direct+10us | S1 | 0 / 21 | 0,55 | 0,61 | 0,89 | 0,90 |
| RIDER-1346917136 | direct+10us | S2 | 0 / 21 | 0,14 | 0,058 | 2,4 | 0,15 |
| RIDER-1346917136 | direct+10us | S3 | 0 / 21 | 0,19 | 0,11 | 1,7 | 0,29 |
| RIDER-1346917136 | direct+30us | R1 | 0 / 21 | 1,6 | 0,99 | 1,6 | -0,91 |
| RIDER-1346917136 | direct+30us | S1 | 0 / 21 | 0,55 | 0,55 | 1,0 | 0,84 |
| RIDER-1346917136 | direct+30us | S2 | 0 / 21 | 0,096 | 0,057 | 1,7 | -0,27 |
| RIDER-1346917136 | direct+30us | S3 | 0 / 21 | 0,12 | 0,095 | 1,2 | 0,17 |
| RIDER-1346917136 | full | R1 | 0 / 21 | 1,4 | 1,3 | 1,1 | 0,53 |
| RIDER-1346917136 | full | S1 | 0 / 21 | 0,12 | 0,75 | 0,15 | 1,00 |
| RIDER-1346917136 | full | S2 | 0 / 21 | 0,0084 | 0,086 | 0,099 | 0,097 |
| RIDER-1346917136 | full | S3 | 0 / 21 | 0,045 | 0,15 | 0,31 | -0,038 |
| RIDER-1332496276 | direct+10us | R1 | 215 / 215 | ≥ 2,5 | ≥ 3,3 | ≥ 0,75 | 0,67 |
| RIDER-1332496276 | direct+10us | S1 | 128 / 215 | 4,4 | ≥ 5,9 | ≥ 0,75 | 0,67 |
| RIDER-1332496276 | direct+10us | S2 | 0 / 215 | 0,021 | 0,24 | 0,086 | 0,77 |
| RIDER-1332496276 | direct+10us | S3 | 0 / 215 | 0,028 | 0,72 | 0,039 | 0,61 |
| RIDER-1332496276 | direct+30us | R1 | 208 / 215 | ≥ 2,4 | ≥ 3,2 | ≥ 0,76 | 0,69 |
| RIDER-1332496276 | direct+30us | S1 | 130 / 215 | 4,5 | ≥ 5,9 | ≥ 0,76 | 0,70 |
| RIDER-1332496276 | direct+30us | S2 | 0 / 215 | 0,037 | 0,21 | 0,18 | 0,77 |
| RIDER-1332496276 | direct+30us | S3 | 0 / 215 | 0,055 | 0,41 | 0,14 | 0,60 |
| RIDER-1332496276 | full | R1 | 215 / 215 | ≥ 2,3 | ≥ 2,8 | ≥ 0,81 | 0,67 |
| RIDER-1332496276 | full | S1 | 126 / 215 | 4,2 | ≥ 5,9 | ≥ 0,72 | 0,69 |
| RIDER-1332496276 | full | S2 | 0 / 215 | 0,027 | 0,16 | 0,17 | 0,80 |
| RIDER-1332496276 | full | S3 | 0 / 215 | 0,036 | 0,32 | 0,11 | 0,71 |
| RIDER-1532432635 | direct+10us | R1 | 237 / 241 | ≥ 2,1 | ≥ 3,2 | ≥ 0,68 | 0,68 |
| RIDER-1532432635 | direct+10us | S1 | 29 / 241 | 1,2 | 1,8 | 0,67 | 0,53 |
| RIDER-1532432635 | direct+10us | S2 | 0 / 241 | 0,15 | 0,97 | 0,16 | 0,70 |
| RIDER-1532432635 | direct+10us | S3 | 0 / 241 | 0,22 | 1,6 | 0,14 | 0,69 |
| RIDER-1532432635 | direct+30us | R1 | 196 / 241 | ≥ 2,0 | ≥ 2,7 | ≥ 0,73 | 0,27 |
| RIDER-1532432635 | direct+30us | S1 | 17 / 241 | 0,98 | 1,5 | 0,65 | 0,29 |
| RIDER-1532432635 | direct+30us | S2 | 0 / 241 | 0,12 | 0,74 | 0,16 | 0,51 |
| RIDER-1532432635 | direct+30us | S3 | 0 / 241 | 0,15 | 1,4 | 0,11 | 0,49 |
| RIDER-1532432635 | full | R1 | 175 / 241 | ≥ 1,8 | ≥ 2,5 | ≥ 0,74 | 0,47 |
| RIDER-1532432635 | full | S1 | 14 / 241 | 0,83 | 1,2 | 0,67 | 0,32 |
| RIDER-1532432635 | full | S2 | 0 / 241 | 0,11 | 0,57 | 0,19 | 0,043 |
| RIDER-1532432635 | full | S3 | 0 / 241 | 0,13 | 1,0 | 0,13 | 0,11 |

Izgara kestiricisiyle de CRB-en iyi dedektör ana vakada 12 hücrenin yalnızca 2'sinde RMSE-en iyi dedektördür. Diğer iki hastada hiçbir hücrede değildir. RIDER-1332496276'da ρ 0,60 ile 0,80 ve oran 0,039 ile 0,81 arasındadır. Yani bu hastada CRB'ye göre seçilen dedektör en iyi dedektör değildir, ama medyan dedektörden daha iyidir. RIDER-1532432635'te ρ 0,043 ile 0,70 ve oran 0,11 ile 0,74 arasındadır. Ana vakada ρ −0,91 ile 1,00 arasında değişir. Bu vakada yalnızca 21 dedektör vardır. Şekil 6 doğrudan varış + 10 µs penceresinde dedektör başına CRB ve RMSE değerlerini gösterir. Problarda da benzer aralıklar bulundu (GRIDSEARCH_RESULTS.md, bölüm 4).

![Şekil 6](figures/sekil4c_crb_rmse_sacilim.png)

**Şekil 6.** Dedektör başına CRB ve R1 RMSE, doğrudan varış + 10 µs penceresi, ızgara kestiricisi, üç hasta. × işaretli dedektörlerin en az bir doymuş çekilişi vardır.

## 8. Sınırlamalar

- **2B.** Tüm sonuçlar her hasta için tek bir BT kesitinden gelir. Kesitin dışına çıkan dalgalar modellenmez.
- **Üç hasta.** Ana kanıt RIDER-1532432635 ve RIDER-1332496276'ya dayanır. Ana vakanın yalnızca 21 kabul edilebilir dedektörü vardır.
- **Otuz çekiliş.** R1 her hasta için 30 rastgele çekiliş kullanır.
- **Doyma.** Kestirici şablon aralığının dışındaki bir sapmayı veremez. Doymuş değerler alt sınırdır. Tek dedektör hücrelerinin 36'sının 6'sında CRB-en iyi dedektör doymuştur. RIDER-1332496276'da doğrudan varış + 10 µs penceresinde R1 için doymamış dedektör yoktur. Bu yüzden orada RMSE-en iyi dedektör yoktur.
- **Kestirici.** Gauss-Newton sonuçları çoğu çözümde ızgara taramasıyla aynıdır. Ancak J(R) eğrisinin birden fazla yerel minimumu olan çözümlerde iki kestirici birkaç milimetre farklı sonuç verebilir (bölüm 7.1). Genliği serbest bırakmak da sapmayı değiştirir (bölüm 7.2).
- **Akciğer.** Kaynaklarda akciğer için bir yayılım değeri olmadığından, akciğer R1'de nominal ses hızında kalır.
- **Harita düzeltmesi.** Düzeltilmiş harita (v3), akustik haritadaki bir etiketleme hatasını düzeltir. Düzeltmeden önce, akciğer maskesi dışında kalan ve HU değeri −900 ile −250 arasında olan vücut vokselleri iç hava (1,14 kg/m³, 353 m/s) olarak işleniyordu. v3 iki şeyi değiştirir. Bu aralıktaki iç vokseller artık akciğerdir. Deriye 1,5 mm'den yakın olanlar ise artık 1540 m/s ve 1050 kg/m³ değerleriyle yumuşak dokudur. Düzeltmeden önce kabul edilebilir dedektörlerin çoğu böyle bir vokselin yanındaydı. Bu dedektörlerde CRB düzeltmeden sonra daha düşüktür (hasta başına medyan). Düşüş tüm kayıt penceresinde 3,9 ile 5,3 kat, doğrudan varış + 30 µs penceresinde 7,1 ile 7,9 kat ve doğrudan varış + 10 µs penceresinde 8,1 ile 12 kattır. Eski haritayı kullanan önceki sonuçlar, tüm v2 sayıları dahil, bu hatayı taşır.
