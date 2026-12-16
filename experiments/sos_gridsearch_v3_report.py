"""GRIDSEARCH_RESULTS.md from scratchpad/gridsearch_v3/<subject>.json (via docs/sos_beamangle/gridsearch/summary.json).

Turkish report for the graduation thesis. Every number in the markdown is read from summary.json.
Also writes differences.csv (|grid - GN| > 0.05 mm) and multiple_minima.csv (J with > 1 local minimum).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

from sos_gridsearch_v3 import OUT as DATA  # noqa: E402
from sos_mismatch_2d import S_SCENARIOS, SUBJECTS, WINDOWS  # noqa: E402

DOCS = REPO / "docs/sos_beamangle"
OUT = DOCS / "gridsearch"
LEVELS = ["single", "w5", "w10", "w20"]
LEVEL_TR = {"single": "tek dedektör", "w5": "prob 5 mm", "w10": "prob 10 mm", "w20": "prob 20 mm"}
GROUPS = ["R1"] + list(S_SCENARIOS)
TOL_MM = 0.05


def f(x, d=2):
    if x is None:
        return "yok"
    if x == 0:
        return "0"
    from math import floor, log10
    return f"{x:.{max(0, d - 1 - floor(log10(abs(x))))}f}".replace(".", ",")


def rows_of(names, group):
    return [i for i, n in enumerate(names) if (n.startswith("R1") if group == "R1" else n == group)]


def rmse_set(bias, sat, crb, idx, group):
    """Per position: |bias| (R1: RMS over draws, edge values kept) and saturated flag (R1: any draw)."""
    b, s = bias[idx], sat[idx]
    if group == "R1":
        return np.sqrt(np.mean(b ** 2, 0)), s.any(0)
    return np.abs(b[0]), s[0]


def summarise_patient(d, diff_rows, minima_rows):
    names = d["names"]
    out = {"span_mm": d["span_mm"], "n_grid": d["n_grid"], "levels": {}}
    for level in LEVELS:
        L = d["levels"][level]
        centres = L["centres"]
        lv = {"n_positions": len(centres), "runtime_s": L["runtime_s"], "cells": {}}
        for w in WINDOWS:
            crb = np.array(L["crb_mm"][w])
            gb, gs = np.array(L["grid"]["bias"][w]), np.array(L["grid_sat"]["sat"][w])
            ab, as_ = np.array(L["grid"]["bias_a"][w]), np.array(L["grid_sat"]["sat_a"][w])
            av = np.array(L["grid"]["a"][w])
            nb, ns = np.array(L["gn"]["bias"][w]), np.array(L["gn"]["sat"][w])
            nm = np.array(L["grid"]["n_minima"][w])
            for si, sc in enumerate(names):
                for j in range(len(centres)):
                    dd = abs(gb[si, j] - nb[si, j])
                    if dd > TOL_MM:
                        diff_rows.append([d["subject"], level, w, sc, centres[j], gb[si, j], nb[si, j], dd,
                                          bool(gs[si, j]), bool(ns[si, j]), int(nm[si, j])])
                    if nm[si, j] > 1:
                        minima_rows.append([d["subject"], level, w, sc, centres[j], int(nm[si, j]), gb[si, j], nb[si, j]])
            for group in GROUPS:
                idx = rows_of(names, group)
                dgn = np.abs(gb[idx] - nb[idx])
                both = ~gs[idx] & ~ns[idx]
                damp = np.abs(ab[idx] - gb[idx])
                both_a = ~gs[idx] & ~as_[idx]
                rm_b, rm_s = rmse_set(gb, gs, crb, idx, group)
                rmse = np.sqrt(rm_b ** 2 + crb ** 2)
                best = int(np.argmin(crb))
                ok = np.flatnonzero(~rm_s)
                rho = spearmanr(crb, rmse)
                cell = {
                    "n_solves": int(dgn.size), "n_positions": len(centres),
                    "gn_diff_median_mm": float(np.median(dgn[both])) if both.any() else None,
                    "gn_diff_max_mm": float(np.max(dgn[both])) if both.any() else None,
                    "gn_n_diff_gt_tol": int(np.sum(dgn > TOL_MM)),
                    "grid_saturated": int(gs[idx].sum()), "gn_saturated": int(ns[idx].sum()),
                    "positions_multi_minima": int(np.sum((nm[idx] > 1).any(0))),
                    "solves_multi_minima": int(np.sum(nm[idx] > 1)),
                    "amp_diff_median_mm": float(np.median(damp[both_a])) if both_a.any() else None,
                    "amp_diff_max_mm": float(np.max(damp[both_a])) if both_a.any() else None,
                    "amp_n_diff_gt_tol": int(np.sum(damp > TOL_MM)),
                    "amp_saturated": int(as_[idx].sum()), "amp_negative_a": int(np.sum(av[idx] < 0)),
                    "amp_a_median": float(np.median(av[idx])),
                    "crb_best_rmse_mm": float(rmse[best]), "crb_best_saturated": bool(rm_s[best]),
                    "median_rmse_mm": float(np.median(rmse)),
                    "median_lower_bound": bool(rm_s.sum() > len(rm_s) / 2), "n_saturated_positions": int(rm_s.sum()),
                    "ratio_crb_best_over_median": float(rmse[best] / np.median(rmse)),
                    "rmse_best_mm": float(rmse[ok].min()) if len(ok) else None,
                    "same_best": (int(ok[np.argmin(rmse[ok])]) == best) if len(ok) else None,
                    "spearman_crb_rmse": None if np.isnan(rho.statistic) else float(rho.statistic),
                    "spearman_p": None if np.isnan(rho.pvalue) else float(rho.pvalue)}
                lv["cells"][f"{w}|{group}"] = cell
        out["levels"][level] = lv
    return out


def lb(x, flag, d=2):
    return ("≥ " if flag else "") + f(x, d)


def markdown(s):
    T = s["timing"]
    L = ["# Izgara taraması kestiricisi, genlik kontrolü ve istatistikler (v3 izleri)", "",
         "`experiments/sos_gridsearch_v3_report.py` tarafından `docs/sos_beamangle/gridsearch/summary.json` dosyasından "
         "üretildi. Kaynak: `scratchpad/gridsearch_v3/<hasta>.json` (`experiments/sos_gridsearch_v3.py`). Yeni k-Wave ya "
         "da TOPAS koşusu yok. v3 dosyalarının üzerine yazılmadı. Sayılar iki anlamlı basamağa yuvarlandı.", "",
         "## 1. Yöntem", "",
         "- **Izgara kestiricisi.** J(R) = ||y − s(R)||², R şablon aralığında 0,01 mm adımlarla. s(R), v3 ile aynı "
         "interpolasyondur: en yakın şablonun çevresindeki 3 şablonla Lagrange interpolasyonu. Kestirim J'nin "
         "ızgaradaki en küçük değeridir.",
         "- **Doyma (v3 kuralı).** En küçük değer ızgaranın ilk ya da son noktasındaysa kestirim doymuştur. |sapma| "
         "kenar değerine eşit tutulur ve bir alt sınırdır. Doymuş bir dedektör RMSE-en iyi seçilemez.",
         "- **Yerel minimum.** Kenarlar dahil ızgara minimumları sayılır. Yalnızca belirginliği J aralığının "
         f"(en büyük J − en küçük J) en az %{s['prominence_percent']:g}'i olanlar sayılır.",
         "- **Genlik kestiricisi.** min_(R,a) ||y − a·s(R)||². a her R için kapalı formda: a = yᵀs / sᵀs. a için kısıt yok.",
         "- **Gauss-Newton (GN) referansı.** Tek dedektörler için v3 sonuçları. Problar için aynı ayarlarla (400 iterasyon) "
         "burada yeniden hesaplandı.",
         "- **Problar.** w = 5, 10, 20 mm. Deri boyunca ±w/2 içindeki dedektörlerin ortalaması. Tüm açıklık kabul edilebilir "
         "olmalı. Gürültü tek dönüştürücünün gürültüsüdür. Pencere merkez dedektörün doğrudan varışını kullanır.",
         "- **RMSE.** sqrt(sapma² + CRB²). R1 için sapma 30 çekilişin RMS'idir. Doymuş çekilişler kenar değeriyle girer. En "
         "az bir çekilişi doymuş olan konum R1 için doymuş sayılır.",
         "- **İşaretler.** Bir hücrede konumların yarısından fazlası doymuşsa medyan RMSE '≥' ile işaretlenir. CRB-en iyi "
         "konum doymuşsa onun RMSE'si de '≥' ile işaretlenir.", ""]
    for subject, p in s["patients"].items():
        L += [f"## 2. Izgara ile Gauss-Newton farkı: {subject}", "",
              f"Şablon aralığı [{f(p['span_mm'][0], 3)}, {f(p['span_mm'][1], 3)}] mm, {p['n_grid']} ızgara noktası. "
              f"'> {f(TOL_MM)} mm' sütunu, ızgara ile GN arasındaki farkın {f(TOL_MM)} mm'yi geçtiği çözüm sayısıdır. "
              "Medyan ve en büyük fark, ikisinin de doymadığı çözümler üzerindendir.", "",
              "| düzey | pencere | senaryo | çözüm | fark medyanı (mm) | en büyük fark (mm) | > 0,05 mm | doymuş, ızgara | doymuş, GN | birden fazla yerel min. olan konum |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for level in LEVELS:
            for w in WINDOWS:
                for g in GROUPS:
                    c = p["levels"][level]["cells"][f"{w}|{g}"]
                    L.append(f"| {LEVEL_TR[level]} | {w} | {g} | {c['n_solves']} | {f(c['gn_diff_median_mm'])} | "
                             f"{f(c['gn_diff_max_mm'])} | {c['gn_n_diff_gt_tol']} | {c['grid_saturated']} | "
                             f"{c['gn_saturated']} | {c['positions_multi_minima']} / {c['n_positions']} |")
        L.append("")
    L += ["Farkın 0,05 mm'yi geçtiği tüm çözümler `gridsearch/differences.csv`, J'nin birden fazla yerel minimumu olan tüm "
          "çözümler `gridsearch/multiple_minima.csv` dosyasındadır.", "", "## 3. Genlik kestiricisi", "",
          "Genlik kestiricisinin sapması ile ızgara kestiricisinin sapması arasındaki fark (ikisinin de doymadığı çözümler).", "",
          "| hasta | düzey | pencere | senaryo | fark medyanı (mm) | en büyük fark (mm) | > 0,05 mm | doymuş, genlik | negatif a | a medyanı |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for subject, p in s["patients"].items():
        for level in LEVELS:
            for w in WINDOWS:
                for g in GROUPS:
                    c = p["levels"][level]["cells"][f"{w}|{g}"]
                    L.append(f"| {subject} | {LEVEL_TR[level]} | {w} | {g} | {f(c['amp_diff_median_mm'])} | "
                             f"{f(c['amp_diff_max_mm'])} | {c['amp_n_diff_gt_tol']} | {c['amp_saturated']} | "
                             f"{c['amp_negative_a']} | {f(c['amp_a_median'], 3)} |")
    for subject, p in s["patients"].items():
        L += ["", f"## 4. CRB-en iyi konumun RMSE'si ve CRB-RMSE korelasyonu: {subject}", "",
              "Izgara kestiricisinin sapmasıyla. 'oran' = CRB-en iyi konumun RMSE'si / medyan RMSE. ρ = konumlar üzerinde "
              "CRB ile RMSE arasındaki Spearman korelasyonu.", "",
              "| düzey | pencere | senaryo | konum | doymuş konum | CRB-en iyi RMSE (mm) | medyan RMSE (mm) | oran | en iyi RMSE (mm) | aynı konum | ρ (p) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for level in LEVELS:
            for w in WINDOWS:
                for g in GROUPS:
                    c = p["levels"][level]["cells"][f"{w}|{g}"]
                    rho = "yok" if c["spearman_crb_rmse"] is None else f"{f(c['spearman_crb_rmse'])} ({c['spearman_p']:.1g})"
                    same = "yok" if c["same_best"] is None else ("evet" if c["same_best"] else "hayır")
                    L.append(f"| {LEVEL_TR[level]} | {w} | {g} | {c['n_positions']} | {c['n_saturated_positions']} | "
                             f"{lb(c['crb_best_rmse_mm'], c['crb_best_saturated'])} | {lb(c['median_rmse_mm'], c['median_lower_bound'])} | "
                             f"{lb(c['ratio_crb_best_over_median'], c['crb_best_saturated'] or c['median_lower_bound'])} | "
                             f"{f(c['rmse_best_mm'])} | {same} | {rho} |")
    L += ["", "## 5. Süreler ve yeni hasta için koşu sayısı", "",
          f"Donanım: {T['hardware']}. k-Wave: {T['kwave_binary']}. TOPAS: {T['topas']}.", "",
          "| koşu | ayar | süre (medyan) | aralık | not |", "|---|---|---|---|---|"]
    for r in T["rows"]:
        L.append(f"| {r['run']} | {r['setting']} | {r['median']} | {r['range']} | {r['note']} |")
    L += ["", "Yeni bir hasta için v3 sonuçlarını üretmek gereken koşular (2B, tek demet açısı):", "",
          "| adım | koşu sayısı | tahmini süre |", "|---|---|---|"]
    for r in T["new_patient"]:
        L.append(f"| {r['step']} | {r['n']} | {r['time']} |")
    L += ["", T["new_patient_note"], ""]
    return "\n".join(L)


TIMING = {
    "hardware": "MacBook Pro (Mac15,11), Apple M3 Max, 14 çekirdek (10 performans + 4 verimlilik), 36 GB bellek",
    "kwave_binary": "k-wave-python 0.6.2, macOS OpenMP ikili dosyası (kspaceFirstOrder-OMP), koşu başına 4 iş parçacığı",
    "topas": "OpenTOPAS (/Applications/TOPAS/OpenTOPAS-install), koşu başına 10 iş parçacığı",
    "rows": [
        {"run": "2B k-Wave ileri simülasyonu, ek hastalar, tek başına", "setting": "375×480 ve 360×480 ızgara, 5979 ve 6202 zaman adımı",
         "median": "15,4 ile 15,9 s", "range": "14,7 ile 19,0 s", "note": "Deney A koşuları (her hasta 91)"},
        {"run": "2B k-Wave ileri simülasyonu, 3 hasta paralel", "setting": "ana vaka 392×490, 6381 adım",
         "median": "21,2 ile 23,1 s", "range": "15,8 ile 25,4 s", "note": "v3 koşuları (hasta başına 42 ile 44)"},
        {"run": "2B k-Wave ileri simülasyonu, TOPAS ile aynı anda", "setting": "ana vaka",
         "median": "yaklaşık 54 s", "range": "17,9 ile 109,8 s", "note": "Deney A ana vaka, TOPAS çalışırken"},
        {"run": "TOPAS, 1 milyon proton", "setting": "3B BT, tam doz", "median": "317 ile 375 s (hasta başına)",
         "range": "249 ile 1167 s", "note": "uzun koşular bilgisayar pildeyken"},
        {"run": "TOPAS, 30 bin proton (deneme koşusu)", "setting": "enerji düzeltmesi", "median": "59 s",
         "range": "47 ile 76 s", "note": "20 koşu"},
    ],
    "new_patient": [
        {"step": "TOPAS deneme koşusu (enerji düzeltmesi)", "n": "1", "time": "yaklaşık 1 dk"},
        {"step": "TOPAS şablonları, 1 milyon proton (E0, ±1, ±2, ±4, ±8 MeV)", "n": "9", "time": "yaklaşık 50 ile 60 dk"},
        {"step": "Akciğere düşen şablon atılırsa ek şablon (isteğe bağlı)", "n": "1 ile 2", "time": "her biri yaklaşık 6 dk"},
        {"step": "2B k-Wave: nominal şablonlar + 33 gerçek harita (R1 30, S1 ile S3)", "n": "42", "time": "yaklaşık 11 ile 16 dk"},
        {"step": "v3 analizi (referans sapma, kontroller, indeks)", "n": "1", "time": "yaklaşık 20 dk"},
        {"step": "Prob analizi (w = 5, 10, 20 mm, Gauss-Newton)", "n": "1", "time": "yaklaşık 45 dk"},
        {"step": "Izgara taraması (bu rapor)", "n": "1", "time": "birkaç saniye (GN prob karşılaştırması hariç)"},
    ],
    "new_patient_note": "Toplam: 10 ile 12 TOPAS koşusu ve 42 k-Wave koşusu, yaklaşık 2,5 ile 3 saat. Deney A (91 k-Wave "
                        "koşusu, yaklaşık 25 dk) ve demet açısı deneyi (açı başına 1 deneme + 2 TOPAS koşusu ve 1 k-Wave "
                        "koşusu, 16 açı için 48 TOPAS ve 16 k-Wave) bu sayıya dahil değildir.",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    diff_rows, minima_rows = [], []
    patients = {}
    prominence = None
    for subject in SUBJECTS:
        d = json.loads((DATA / f"{subject}.json").read_text())
        prominence = d["prominence_fraction"] * 100
        patients[subject] = summarise_patient(d, diff_rows, minima_rows)
    summary = {"prominence_percent": prominence, "patients": patients, "timing": TIMING,
               "n_differences": len(diff_rows), "n_multi_minima": len(minima_rows)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    with open(OUT / "differences.csv", "w", newline="") as h:
        wr = csv.writer(h)
        wr.writerow(["subject", "level", "window", "scenario", "centre", "grid_bias_mm", "gn_bias_mm", "abs_diff_mm",
                     "grid_saturated", "gn_saturated", "n_local_minima"])
        wr.writerows(diff_rows)
    with open(OUT / "multiple_minima.csv", "w", newline="") as h:
        wr = csv.writer(h)
        wr.writerow(["subject", "level", "window", "scenario", "centre", "n_local_minima", "grid_bias_mm", "gn_bias_mm"])
        wr.writerows(minima_rows)
    (DOCS / "GRIDSEARCH_RESULTS.md").write_text(markdown(json.loads((OUT / "summary.json").read_text())))


if __name__ == "__main__":
    main()
