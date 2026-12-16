# Speed-of-sound uncertainty per tissue class: sources found in the local library

Written 2026-10-08. This is a reading task only; no code or config was changed. It
supersedes the "no literature σ found" statement in ASSUMPTIONS.md E-1. That statement
was based on failed web fetches, and the local PDF library had not been searched.

## Method

1. `docs/` and `docs/plans/` were searched first. **No per-class SoS σ is recorded there.**
   `config/acoustic_evidence.yaml` (not `docs/`) already points to Pichardo 2011, Webb
   2018 and Dunn 1986; every one of those values was re-read from the PDF below.
2. All 54 PDFs were text-extracted with `pdftotext`: 53 in `ptoron therapy collection/`
   and 1 in the repo root.
3. Every number below was read back from the PDF. Where the text layer was unreliable
   (Dunn 1986) or the table layout could misalign (Jones 2018, Renaud 2018 Table 2,
   Oelze 2008 Table I), the page was rendered to an image and read visually.
4. One PDF has no text layer and was not searched: *Localizing the Proton Bragg Peak In
   Viv…ific Transducer-Placement Optimization*. No web search was needed.

Uncertainty types, kept separate:
- **(a)** nominal SoS value or range
- **(b)** error of the HU→SoS conversion
- **(c)** variation between patients or samples

"Page" is the PDF page index; the printed journal page is given in brackets where
the PDF has one. Values marked **derived** are my arithmetic on the quoted numbers,
not values printed in the source.

## Table

| class | value | type | file | page | exact quote | tissue and measurement method |
|---|---|---|---|---|---|---|
| fat | 1450 m/s | a | 1_Medical Imaging Signals and Systems.pdf | 356 [337] | "Fat 920 1,450" (Table 10.1 row: density, speed) | textbook compilation, no method or frequency given in the table |
| fat | 1440 m/s (literature) vs 1453 m/s (HU-mapped): +13 m/s, **derived +0.9 %** | b | Jones_2018_Phys._Med._Biol._63_025018.pdf | 5 [4] | "Fat/Adipose −100 to −50 … 1440 −70 1453" (Table 1: c, HU, c_HU) | literature value from Hasgall 2014 database vs value assigned by the paper's HU mapping (Mast 2000 relation) at −70 HU; one comparison, not a statistical spread |
| fat | not found | c | — | — | — | — |
| soft tissue | 1400–1700 m/s | a | In vivo ultrasound imaging of the bone cortex.pdf (Renaud 2018) | 3 [2] | "than that in soft tissues (1400–1700 m s−1 (Shung 2015))" | secondary citation (Shung 2015), not measured in this paper |
| soft tissue (blood / kidney / liver) | 1570 / 1560 / 1570 m/s | a | 1_Medical Imaging Signals and Systems.pdf | 356 [337] | "Blood 1,060 1,570", "Kidney 1,040 1,560", "Liver 1,060 1,570" (Table 10.1) | textbook compilation |
| soft tissue (muscle) | 1588 vs 1567 m/s: −21 m/s, **derived −1.3 %** | b | Jones_2018_Phys._Med._Biol._63_025018.pdf | 5 [4] | "Muscle … 1588 42 1567" | literature (Hasgall 2014) vs HU-mapped at 42 HU; one comparison |
| soft tissue (liver) | 1586 vs 1578 m/s: −8 m/s, **derived −0.5 %** | b | same | 5 [4] | "Liver … 1586 53 1578" | same as above |
| soft tissue (kidney) | 1554 vs 1568 m/s: +14 m/s, **derived +0.9 %** | b | same | 5 [4] | "Kidney … 1554 43 1568" | same as above |
| soft tissue (blood) | 1578 vs 1580 m/s: +2 m/s, **derived +0.1 %** | b | same | 5 [4] | "Blood … 1578 55 1580" | same as above |
| soft tissue (cutaneous) | 1680 ± 30, 1570 ± 20, 1610 ± 30, 1550 ± 10 m/s. Across the 4 site means: range 1550–1680, **derived SD 57 m/s = 3.6 %** of mean 1602.5 | c | In vivo ultrasound imaging of the bone cortex.pdf (Renaud 2018) | 12 [11] | "Radius volunteer 1 1680 ± 30 … Tibia volunteer 2 1550 ± 10" (Table 2) | **in vivo**, 2 healthy volunteers × 2 sites (radius, tibia), 2.5 MHz phased array (p7), wave speed by autofocus; n = 4 is very small |
| cortical bone | 2800–4200 m/s | a | Renaud 2018 | 3 [2] | "speed of sound in cortical bone is much larger (2800 to 4200 m s−1 (Granke et al 2011))" | secondary citation (Granke 2011) |
| cortical bone | 2384 m/s at 270 kHz | a | Pichardo_2011_Phys._Med._Biol._56_219.pdf | 3 [220] | "speed of sound for cortical bone were estimated to be 2384(±130)" | ex vivo human skull (7 specimens, fresh cadavers, initially formalin-fixed), 270 kHz, CT-density functions |
| cortical bone (skull, mixed) | best-model residual SD **160 m/s** (best R² = 0.53); **derived 6.3 %** of the midpoint 2555 m/s of the measured range 1996–3114 m/s | b | Measurements_of_the_Relationship_Between_CT_Hounsfield_Units_and_Acoustic_Velocity….pdf (Webb 2018) | 11 | "the standard deviation of the difference between the modeled and measured velocity … is 160 m/s" | ex vivo human skull, 91 fragments from 2 skulls, 80 CT scans, 500 kHz transducer; HU→velocity linear models |
| cortical bone (skull, mixed) | CT explains 23–53 % of velocity variance | b | Webb 2018 | 1 | "CT is able to account for 23%–53% of the variation in velocity" | same as above |
| cortical bone | 1376 HU: literature 3515 vs HU-mapped 2544 m/s, −971 m/s, **derived −28 %** | b | Jones 2018 | 5 [4] | "Bone (cortical) >1000 … 3515 1376 2544" | literature vs HU-mapped; one comparison |
| cortical bone | ±130 m/s at 270 kHz, **derived 5.5 %** of 2384 | c | Pichardo 2011 | 3 [220] | "the average values (±s.d.) of the speed of sound for cortical bone were estimated to be 2384(±130)" | s.d. across 33 measurement locations on 7 ex vivo human skulls, 270 kHz |
| cortical bone | 2448 ± 166 m/s at 270 kHz (delay-based layer estimate), **derived 6.8 %** | c | Pichardo 2011 | 28 [245] | "speed of sound for cortical bone were 2448(±166)" | same specimens; layer-delay method instead of the density function |
| cortical bone (radial) | 3240 ± 140, 3240 ± 100, 3240 ± 100, 3270 ± 40 m/s | c | Renaud 2018 | 12 [11] | "Cortical bone radial … 3240 ± 140 … 3270 ± 40" (Table 2) | in vivo, 2 volunteers × 2 sites, 2.5 MHz; long bones, not ribs |
| trabecular bone | 2140 m/s at 270 kHz | a | Pichardo 2011 | 3 [220] | "For trabecular bone … the speeds of sound were 2140(±130)" | ex vivo human skull diploë, 270 kHz |
| trabecular (cancellous) bone | literature 2118 vs HU-mapped 1716 m/s at 260 HU, −402 m/s, **derived −19 %** | b | Jones 2018 | 5 [4] | "Bone (cancellous) 125–300 … 2118 260 1716" | literature vs HU-mapped; one comparison |
| trabecular bone | ±130 m/s, **derived 6.1 %** of 2140 | c | Pichardo 2011 | 3 [220] | "the speeds of sound were 2140(±130)" | s.d. across ex vivo skull locations, 270 kHz |
| lung | 604 m/s (0.35 g/cm³) to 976 m/s (0.7 g/cm³) at 1 MHz | a | Dunn_1986_lung_frequency_inflation.pdf | 1 [1248] | "0.35 1 604" … "0.7 1 976" (Table I: density, MHz, m/s) | freshly excised canine lung, 35.0 ± 0.1 °C, 1–5 MHz |
| lung | 583 m/s (350–360 kg/m³) to 948 m/s (720 kg/m³) | a | Oelze_2008_lung_impedance_inflation.pdf | 3 [2342] | "350–360 … 583.0" … "720 948.0" (Table I) | values of Pedersen and Ozcan 1986 reproduced by Oelze, 10–800 kHz (Table I footnote d) |
| lung | about 10 m/s measurement uncertainty | measurement precision (not a/b/c) | Dunn 1986 | 1 [1248] | "the speed of sound to an uncertainty of about 10³ cm/s" | instrument/standing-wave precision, not variation between samples |
| lung | literature 949.3 vs HU-mapped 682 m/s at −741 HU, −267 m/s, **derived −28 %** | b | Jones 2018 | 5 [4] | "Lung −1000 to −150 … 949.3 −741 682" | literature vs HU-mapped; one comparison |
| lung | not found | c | — | — | — | Dunn 1986 shows between-measurement ranges only graphically (Fig. 1, 0.7 g/cm³ only); no number is printed |

## What the sources support (short list)

The table keeps type (b) and type (c) separate; this list does the same. Every
percentage is derived as described in the table.

- **Fat:**
  - (b) one single-point mapping difference, +0.9 % (Jones 2018).
  - (c) not found.
  - No sourced spread exists, so no σ is supported.
- **Soft tissue:**
  - (b) single-point mapping differences of 0.1–1.3 % across 4 tissues (Jones 2018).
  - (c) 3.6 % between 4 in vivo sites in 2 volunteers (Renaud 2018, 2.5 MHz, n = 4).
  - Supported σ ≈ 1 % (conversion) and ≈ 3.6 % (between subjects/sites), with a very
    small n.
- **Cortical bone:**
  - (b) 160 m/s ≈ 6.3 % (Webb 2018, skull, 500 kHz).
  - (c) 5.5 % (±130 m/s) or 6.8 % (±166 m/s) (Pichardo 2011, skull, 270 kHz).
  - Supported σ ≈ 5–7 % for both types. Both sources are skull, not rib.
- **Trabecular bone:**
  - (c) 6.1 % (±130 m/s, Pichardo 2011, skull, 270 kHz).
  - (b) only one single-point mapping difference, −19 % (Jones 2018); no spread.
  - Supported σ ≈ 6 % (between samples).
- **Lung:**
  - (a) ranges 583–976 m/s depending on inflation and frequency.
  - (b) one single-point mapping difference, −28 % (Jones 2018).
  - (c) not found.
  - No sourced σ.

**Classes with no source for a spread (σ):**
- fat: types (b) and (c)
- lung: types (b) and (c)
- trabecular bone: type (b)

The (b) values from Jones 2018 are single comparisons between one HU mapping and one
literature value, not standard deviations.

Caveats for using these numbers as Experiment A σ:
- Only Pichardo 2011 (270 kHz) is close to the protoacoustic band. The others are
  0.5–2.5 MHz.
- No source measures rib bone or human lung.
- Experiment A perturbs the *existing* nominal map, which gives fat the soft-tissue SoS
  (1540 m/s). The fat nominal value itself (1440–1450 m/s in two sources) differs from
  that map by ~6 %.
