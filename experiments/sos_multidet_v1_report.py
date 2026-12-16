"""docs/sos_beamangle/MULTIDET_RESULTS.md from scratchpad/multidet_v1/summary.json (Turkish)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))

from sos_gridsearch_v3_report import f, lb  # noqa: E402
from sos_multidet_v1 import GROUPS, OUT, WINDOWS  # noqa: E402

DOC = REPO / "docs/sos_beamangle/MULTIDET_RESULTS.md"
GROUP_TR = {"R1": "R1", "S1_fat_1445": "S1", "S2_bone_minus19": "S2", "S3_bone_minus28": "S3"}


def pct(x):
    return f"%{f(100 * x)}" if x else "%0"


def best(d):
    return "yok (hepsi doymuş)" if d["best_rmse_mm"] is None else f(d["best_rmse_mm"])


def main():
    s = json.loads((OUT / "summary.json").read_text())
    P = s["patients"]
    L = ["# 1 dedektör ile 2 dedektörün karşılaştırılması (v3 izleri)", "",
         "`experiments/sos_multidet_v1_report.py` tarafından `scratchpad/multidet_v1/summary.json` dosyasından üretildi "
         "(`experiments/sos_multidet_v1.py`). Yeni k-Wave ya da TOPAS koşusu yok. v3 ve gridsearch_v3 dosyalarının üzerine "
         "yazılmadı. Sayılar iki anlamlı basamağa yuvarlandı.", "",
         "Hastalar: " + ", ".join(f"{p['label']} = {k}" for k, p in P.items()) + ".", "",
         "## 1. Yöntem", "",
         f"- **Çiftler.** Kabul edilebilir dedektörlerden tüm çiftler. E0 Bragg tepesinden (planlanan demet hattı üzerinde, "
         f"E0 dozunun tepe derinliği) bakınca iki dedektör arasındaki açı en az {s['min_angle_deg']:g}° olmalı. Çift sayısı "
         f"{s['max_pairs']} üzerindeyse rastgele örnekleme yapılacaktı. Hiçbir hastada gerekmedi.",
         "- **CRB.** CRB_çift = σ / sqrt(‖g_i‖² + ‖g_j‖²). Her terim v3'teki dt/dt_ref düzeltmesiyle ve her dedektörün kendi "
         "penceresinde hesaplanır.",
         "- **Kestirici.** J(R) = ‖y_i − s_i(R)‖² + ‖y_j − s_j(R)‖². Her terim `sos_gridsearch_v3.grid_solve` ile, aynı "
         "ızgara (0,01 mm), aynı interpolasyon ve aynı doyma kuralıyla. Her dedektör kendi penceresini kullanır.",
         "- **RMSE.** sqrt(sapma² + CRB²). R1 için sapma 30 çekilişin RMS'idir. En az bir çekilişi doymuş çift R1 için doymuş "
         "sayılır. En iyi RMSE yalnızca doymamışlar arasından seçilir. Medyan tüm konumlar (doymuşlar alt sınır değeriyle) "
         "üzerindendir. Konumların yarısından fazlası doymuşsa medyan '≥' ile işaretlidir. CRB-en iyi çift doymuşsa onun "
         "RMSE'si '≥' ile işaretlidir.",
         "- **Kontrol.** Tek dedektör sonuçları bu kodda yeniden hesaplandı. CRB ve ızgara sapması `scratchpad/gridsearch_v3/"
         "<hasta>.json` ile birebir aynı (en büyük fark 0). En iyi, medyan ve CRB-en iyi RMSE, 48 hücrenin hepsinde "
         "`docs/sos_beamangle/gridsearch/summary.json` ve `scratchpad/gridsearch_v3/RIDER-3115188676_summary.json` ile aynı.", "",
         "## 2. Adım 0: Bragg tepesinin demet hattından yana sapması", "",
         "`topas_summary.json` içindeki `dryrun_lateral_offset_mm`, `sos_beamangle_2d.lateral_offset_mm` ile hesaplanır. "
         "Deneme koşusunun dozunda (30 bin proton, düzeltilmemiş WEPL enerjisi), Bragg tepesinin 30 mm ile 5 mm önündeki "
         "bölgede, demet hattına dik ±15 mm içinde dozla ağırlıklı yanal ağırlık merkezidir. Yani tepenin kendisini değil, "
         "tepeden önceki demet gövdesini ölçer ve son (E0) dozdan değil deneme dozundan gelir.", "",
         "Burada E0 dozunda (1 milyon proton) ölçüldü: tepe derinliğinin ±2 mm'si içinde demet hattına dik doz profili, ±15 mm. "
         "İşaret: + yönü v = (u_sütun, −u_satır), 0° demette +satır (arka) yönüdür.", "",
         "| hasta | E0 (MeV) | tepe derinliği (mm) | tepede ağırlık merkezi (mm) | tepede profil maksimumu (mm) | tepede profil FWHM (mm) | E0, tepe önü ağırlık merkezi (mm) | dryrun_lateral_offset_mm |",
         "|---|---|---|---|---|---|---|---|"]
    for p in P.values():
        a = p["lateral"]
        L.append(f"| {p['label']} | {f(a['energy_mev'], 4)} | {f(a['peak_depth_mm'])} | {f(a['peak_centroid_offset_mm'])} | "
                 f"{f(a['peak_profile_max_offset_mm'])} | {f(a['peak_profile_fwhm_mm'])} | {f(a['proximal_centroid_offset_mm'])} | "
                 f"{f(a['dryrun_lateral_offset_mm'])} |")
    L += ["", "Kaynak: `scratchpad/multidet_v1/<hasta>_lateral.json`. Tepe derinliği v3'teki `r_true_mm` ile aynıdır.", "",
          "## 3. Çift sayıları ve süre", "",
          "| hasta | kabul edilebilir dedektör | tüm çiftler | ≥ 15° çiftler | kullanılan | çifte giren dedektör | en büyük açı (°) | süre (s) |",
          "|---|---|---|---|---|---|---|---|"]
    for p in P.values():
        L.append(f"| {p['label']} | {p['n_detectors']} | {p['n_all_pairs']} | {p['n_feasible_pairs']} | {p['n_pairs_used']} | "
                 f"{p['n_detectors_in_pairs']} | {f(p['max_pair_angle_deg'], 3)} | {p['runtime_s']:.0f} |")
    L += ["", "## 4. Ana tablo", "",
          "(a) 1 dedektör, (b) 2 dedektör. Her hasta için en iyi RMSE (mm), medyan RMSE (mm) ve doymuş konum oranı.", ""]
    head = "| pencere | senaryo | satır | " + " | ".join(f"{p['label']} en iyi | {p['label']} medyan | {p['label']} doymuş"
                                                       for p in P.values()) + " |"
    L += [head, "|" + "---|" * (3 + 3 * len(P))]
    for w in WINDOWS:
        for g in GROUPS:
            for row, key in (("(a)", "single"), ("(b)", "pair")):
                cells = [p["cells"][f"{w}|{g}"][key] for p in P.values()]
                L.append(f"| {w} | {GROUP_TR[g]} | {row} | " + " | ".join(
                    f"{best(c)} | {lb(c['median_rmse_mm'], c['median_lower_bound'])} | {pct(c['saturated_fraction'])}"
                    for c in cells) + " |")
    L += ["", "## 5. Hücre ayrıntısı", "",
          "| hasta | pencere | senaryo | en iyi tek (mm) | en iyi çift (mm) | CRB-en iyi çift (mm) | CRB-en iyi çiftin CRB'si (mm) | medyan çift (mm) | doymuş çift |",
          "|---|---|---|---|---|---|---|---|---|"]
    for p in P.values():
        for w in WINDOWS:
            for g in GROUPS:
                c = p["cells"][f"{w}|{g}"]
                a, b = c["single"], c["pair"]
                L.append(f"| {p['label']} | {w} | {GROUP_TR[g]} | {best(a)} | {best(b)} | "
                         f"{lb(b['crb_best_rmse_mm'], b['crb_best_saturated'])} | {f(b['crb_best_crb_mm'])} | "
                         f"{lb(b['median_rmse_mm'], b['median_lower_bound'])} | {pct(b['saturated_fraction'])} |")
    h1 = P["RIDER-1346917136"]
    n_out = sum(not c["single"]["best_in_a_pair"] for c in h1["cells"].values())
    L += ["", "## 6. Okurken dikkat", "",
          "- 'En iyi' değeri aday sayısı arttıkça iyimser olur: Hasta 4'te 451 tek dedektöre karşı 81050 çift vardır. "
          "Çift ile tek dedektörü adil karşılaştıran sayı medyandır. En iyi çift, ancak önceden seçilebilirse ulaşılabilir.",
          f"- Hasta 1'de {h1['n_all_pairs']} çiftin yalnızca {h1['n_feasible_pairs']}'i 15° koşulunu sağlar. Dedektörler "
          f"tepeden bakınca en fazla {f(h1['max_pair_angle_deg'])}° yayılır ve {h1['n_detectors']} dedektörün yalnızca "
          f"{h1['n_detectors_in_pairs']}'u bir çifte girer. 12 hücrenin {n_out}'sinde en iyi tek dedektör hiçbir uygun çiftte "
          "yoktur. Bu yüzden Hasta 1'de en iyi çift en iyi tek dedektörden kötü olabilir.",
          "- 2B tek kesit, 0° demet, sapma yalnızca ses hızı hatasından. Sonuçlar kesinlik ve sapmayı birlikte içerir "
          "(RMSE), ama başka sapma kaynakları (kaynak şekli, 3B yayılım) yoktur.", ""]
    DOC.write_text("\n".join(L))
    print(DOC)


if __name__ == "__main__":
    main()
