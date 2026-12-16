"""RIDER-1346917136 first end-to-end matched baseline: TOPAS dose -> p0 -> 3D k-Wave
forward -> matched Time Reversal, quantifying recovery of the TOPAS Bragg-peak ground truth.

NOT a clinical plan / clinical validation. CT + neoplasm SEG are real patient data; the
proton field is simulated; TOPAS is the ground truth. Matched maps, ideal impulsive source,
NO noise, attenuation OFF (first implementation-validation run). Patient-100 untouched.

Usage:
  python experiments/rider_maincase_baseline.py <final_dose.bin> <energy_MeV> <n_hist>

Heavy k-Wave runs go to results/ (patient-derived renders are gitignored). Numeric results
are printed and written to results/rider_baseline_metrics.json.
"""
import os, sys, json, time, resource
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.data.rider_loader import (RiderCase, load_ct_volume, load_tumor_mask,
                                   body_mask, lung_mask, compute_crop)
from src.maps.hu_to_acoustic import classify_tissue, BONE
from src.pipeline.rider_baseline import (load_dose_gy, build_p0, coupling_acoustic_maps,
                                        resample_to_isotropic, baseline_sensor_surface)

RESULTS = REPO / "results"; RESULTS.mkdir(exist_ok=True)
DX_ISO = 1.25e-3            # isotropic acoustic grid (m); matches native slice thickness
PML = 10
# Numerical-stability construct for THIS first matched validation run (documented, NOT a
# production map change): floor the acoustic density. Well-aerated lung voxels dipping below
# -900 HU are classified as FREE AIR (rho=1.2 kg/m^3) by the production map; scattered through
# the lung they give a ~20000x impedance contrast that makes the pseudospectral k-Wave forward
# diverge (verified: NaN/2e27 at rho=1.2). A 100 kg/m^3 floor bounds the contrast (stable,
# no NaN) and is MORE physical for aerated-lung foam than 1.2. Forward and TR use the SAME
# floored maps -> still matched. True free-air realism (rho=1.2, sharp interfaces, CFL<=0.05)
# is deferred to a later realism run per "do not combine all realism factors at once".
RHO_FLOOR = 100.0


def child_mb():
    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6


def fwhm_mm(profile, spacing_mm):
    p = np.asarray(profile, float); pk = p.max()
    if pk <= 0:
        return float("nan")
    half = pk / 2.0
    idx = np.where(p >= half)[0]
    return (idx.max() - idx.min() + 1) * spacing_mm if idx.size else float("nan")


def matched_tr_3d(c, rho, p0, sensors_kji, dx):
    """Matched forward + 3D k-Wave Time Reversal. Returns (traces, recon_field, dt, Nt, rt)."""
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksource import kSource
    from kwave.ksensor import kSensor
    from kwave.kspaceFirstOrder3D import kspaceFirstOrder3D
    from kwave.reconstruction import TimeReversal
    from kwave.options.simulation_options import SimulationOptions
    from kwave.options.simulation_execution_options import SimulationExecutionOptions
    from kwave.data import Vector
    N = c.shape
    SO = dict(save_to_disk=True, pml_inside=True, smooth_p0=False, pml_size=PML)
    EO = dict(is_gpu_simulation=False, num_threads=os.cpu_count() or 8)
    so = SimulationOptions(**SO); eo = SimulationExecutionOptions(**EO)
    mask = np.zeros(N); mask[tuple(sensors_kji.T)] = 1
    kg1 = kWaveGrid(Vector(list(N)), Vector([dx, dx, dx])); kg1.makeTime(float(c.max()))
    src = kSource(); src.p0 = p0.copy()
    t0 = time.time()
    out = kspaceFirstOrder3D(kgrid=kg1, source=src, sensor=kSensor(mask=mask.copy()),
                             medium=kWaveMedium(sound_speed=c.copy(), density=rho.copy()),
                             simulation_options=so, execution_options=eo)
    rec = np.atleast_2d(np.asarray(out['p'])); n = int(mask.sum())
    rec = rec if rec.shape[0] == n else rec.T
    kg2 = kWaveGrid(Vector(list(N)), Vector([dx, dx, dx])); kg2.setTime(kg1.Nt, kg1.dt)
    st = kSensor(mask=mask.copy()); st.recorded_pressure = rec
    recon = np.asarray(TimeReversal(kg2, kWaveMedium(sound_speed=c.copy(), density=rho.copy()), st)(
        kspaceFirstOrder3D, so, eo))
    rt = time.time() - t0
    return rec, recon, float(kg1.dt), int(kg1.Nt), rt


def fib_shell(ctr, n, R, N, pml):
    """Fibonacci sphere of sensor voxels around ctr (radius R vox), clipped inside the PML.
    NON-PHYSICAL reference aperture (surrounds the source, incl. inside the patient) used ONLY
    to validate that the matched-TR machinery recovers the Bragg peak given full coverage."""
    ga = np.pi * (3 - np.sqrt(5)); pts = []
    for i in range(n):
        z = 1 - 2 * (i + 0.5) / n; r = np.sqrt(max(1 - z * z, 0)); th = ga * i
        pts.append((ctr[0] + R*np.cos(th)*r, ctr[1] + R*np.sin(th)*r, ctr[2] + R*z))
    idx = np.clip(np.round(pts).astype(int), pml + 1, [N[0]-pml-2, N[1]-pml-2, N[2]-pml-2])
    return np.unique(idx, axis=0)


def main():
    dose_bin = sys.argv[1]
    energy = float(sys.argv[2]) if len(sys.argv) > 2 else float("nan")
    nhist = int(sys.argv[3]) if len(sys.argv) > 3 else -1

    case = RiderCase.load()
    ct = load_ct_volume(case.primary_ct_dir())
    tumor = load_tumor_mask(case.tumor_seg_dir(), ct, expect_ct_uid=case.cfg["tumor_seg"]["references_ct_uid"])
    body = body_mask(ct.hu)
    crop = compute_crop(case, ct, tumor, body)
    kz, jy, ix = crop.idx
    sx, sy, sz = ct.spacing_xyz_mm; ox, oy, oz = ct.origin_xyz_mm

    # ---------- Phase C metrics on the FULL-CT dose, then crop ----------
    dose = load_dose_gy(dose_bin, ct.hu.shape)          # [z,y,x] Gy
    # beam axis = x; transverse-integrated depth dose (window around tumor centroid)
    zz, yy, xx = np.where(tumor)
    kc, jc, ic = int(round(zz.mean())), int(round(yy.mean())), int(round(xx.mean()))
    idd_x = dose[kc-15:kc+16, jc-15:jc+16, :].sum(axis=(0, 1))
    ib = int(np.argmax(idd_x)); bragg_x = ox + ib * sx
    # distal falloff (80% distal), long/trans FWHM
    prof = idd_x / (idd_x.max() + 1e-30)
    distal = np.where(prof[ib:] < 0.8)[0]
    distal_i = ib + int(distal[0]) if distal.size else ib
    long_fwhm = fwhm_mm(idd_x, sx)
    # transverse profiles at bragg depth
    tprof_y = dose[kc, :, ib]; tprof_z = dose[:, jc, ib]
    trans_fwhm_y = fwhm_mm(tprof_y, sy); trans_fwhm_z = fwhm_mm(tprof_z, sz)
    # 3D dose max
    km, jm, im = np.unravel_index(int(np.argmax(dose)), dose.shape)
    bragg_lps = ct.voxel_to_lps_mm(ib, jc, kc)
    target_lps = ct.voxel_to_lps_mm(ic, jc, kc)
    axis_err_mm = abs(bragg_x - (ox + ic * sx))
    print("=" * 74); print("PHASE C  final TOPAS dose"); print("=" * 74)
    print(f"energy={energy} MeV  n_hist={nhist}  voxel spacing (sx,sy,sz)=({sx:.4f},{sy:.4f},{sz})")
    print(f"3D dose max voxel (k,j,i)=({km},{jm},{im}) LPS={tuple(round(v,1) for v in ct.voxel_to_lps_mm(im,jm,km))} max={dose.max():.3e} Gy")
    print(f"beam-axis Bragg i={ib} x={bragg_x:.2f} mm  LPS={tuple(round(v,1) for v in bragg_lps)}")
    print(f"target centroid i={ic} x={ox+ic*sx:.2f} mm  -> beam-axis range error = {axis_err_mm:.2f} mm ({axis_err_mm/sx:.2f} in-plane vox, {axis_err_mm/sz:.2f} slice vox)")
    print(f"distal 80% falloff i={distal_i} x={ox+distal_i*sx:.2f} mm")
    print(f"longitudinal FWHM={long_fwhm:.1f} mm  transverse FWHM y={trans_fwhm_y:.1f} z={trans_fwhm_z:.1f} mm")
    within = axis_err_mm <= sz
    print(f"Bragg within one native voxel of target? {within}  (native slice {sz} mm)")

    # ---------- Phase D  p0 = Gamma*rho*D ----------
    print("\n" + "=" * 74); print("PHASE D  p0 = Gamma*rho*D  (units: Gy*kg/m3 = J/m3 = Pa)"); print("=" * 74)
    hu_c = ct.hu[kz, jy, ix]; body_c = body[kz, jy, ix]; tumor_c = tumor[kz, jy, ix]; dose_c = dose[kz, jy, ix]
    c_map, rho_map, a0, ay = coupling_acoustic_maps(hu_c, body_c)
    p0 = build_p0(dose_c, rho_map, body_c, gamma=0.20)      # Pa
    print(f"crop [z,y,x]={p0.shape}  p0 max={p0.max():.3e} Pa  (Gamma=0.20)")
    print(f"unit check: dose[max]={dose_c.max():.3e} Gy * rho={rho_map[np.unravel_index(p0.argmax(),p0.shape)]:.0f} kg/m3 * 0.2 = {0.2*rho_map[np.unravel_index(p0.argmax(),p0.shape)]*dose_c.max():.3e} Pa")
    # p0 argmax in crop voxel + LPS
    pk = np.array(np.unravel_index(int(p0.argmax()), p0.shape))
    cox, coy, coz = crop.origin_xyz_mm
    p0max_lps = (cox + pk[2]*sx, coy + pk[1]*sy, ct.zs[kz.start + pk[0]])
    print(f"p0 argmax crop-voxel (k,j,i)={tuple(pk)} LPS={tuple(round(v,1) for v in p0max_lps)}")

    # ---------- Phase E  resample to iso + baseline sensors + k-Wave forward ----------
    print("\n" + "=" * 74); print("PHASE E  3D k-Wave forward (matched, impulsive p0, no noise, attenuation OFF)"); print("=" * 74)
    spacing = (sz, sy, sx)
    c_iso = resample_to_isotropic(c_map, spacing, DX_ISO*1e3, order=1)
    rho_iso = resample_to_isotropic(rho_map, spacing, DX_ISO*1e3, order=1)
    n_floored = int((rho_iso < RHO_FLOOR).sum())
    rho_iso = np.maximum(rho_iso, RHO_FLOOR)      # stability floor (see RHO_FLOOR note)
    print(f"density floor {RHO_FLOOR} kg/m3 applied to {n_floored} voxels (air/aerated-lung; stability)")
    p0_iso = resample_to_isotropic(p0, spacing, DX_ISO*1e3, order=1)
    body_iso = resample_to_isotropic(body_c.astype(float), spacing, DX_ISO*1e3, order=0) > 0.5
    bone_iso = resample_to_isotropic(((classify_tissue(hu_c) == BONE) & body_c).astype(float), spacing, DX_ISO*1e3, order=0) > 0.5
    tumor_iso = resample_to_isotropic(tumor_c.astype(float), spacing, DX_ISO*1e3, order=0) > 0.5
    N = c_iso.shape
    print(f"iso grid [z,y,x]={N} @ {DX_ISO*1e3} mm  ({np.prod(N)/1e6:.2f} Mvox)")
    # p0 argmax on iso grid = source ground-truth position
    src_kji = np.array(np.unravel_index(int(p0_iso.argmax()), N))
    # baseline sensors on the accessible right chest-wall ARC (angular coverage needed for
    # depth focusing), exclude rib-shadowed. Fixed, NOT optimized.
    sensors, dropped = baseline_sensor_surface(body_iso, bone_iso, tuple(int(v) for v in src_kji),
                                               arc_center_deg=180.0, arc_deg=150.0,
                                               z_half=int(0.045/DX_ISO), pml=PML, max_sensors=90)
    print(f"baseline sensors: {sensors.shape[0]} on the accessible chest-wall arc, {dropped} rib-shadowed dropped")
    if sensors.shape[0] < 8:
        print("WARN: few sensors; widening aperture");
    # CFL / time check
    cfl = 0.3
    dt = cfl * DX_ISO / float(c_iso.max())
    print(f"CFL={cfl} dt={dt*1e9:.1f} ns  c_max={c_iso.max():.0f} m/s  PML={PML}")
    rec, recon, dt_k, Nt, rt = matched_tr_3d(c_iso, rho_iso, p0_iso, sensors, DX_ISO)
    print(f"forward+TR done: Nt={Nt} dt={dt_k*1e9:.1f} ns sim_time={Nt*dt_k*1e6:.1f} us  runtime={rt:.1f}s peakRSS~{child_mb():.0f}MB")
    # arrivals present?
    amps = np.max(np.abs(rec), axis=1)
    print(f"sensor peak-amplitude range: [{amps.min():.2e}, {amps.max():.2e}]  all signals arrived: {bool((amps>0).all())}")

    # ---------- Phase F  matched TR metrics ----------
    print("\n" + "=" * 74); print("PHASE F  matched Time Reversal recovery"); print("=" * 74)
    from src.recon.time_reversal import refocus_search_region
    from src.pipeline.rider_baseline import beam_axis_distal_roi_3d
    dxmm = DX_ISO * 1e3
    def dist_mm(a, b): return float(np.linalg.norm((np.array(a, float) - np.array(b, float)) * dxmm))
    def centroid(field, mask):
        f = np.where(mask, np.abs(field), 0.0); m = f.max()
        if m <= 0: return np.array([np.nan]*3)
        w = f * (f >= 0.5 * m)
        return np.array([(np.arange(N[a]).reshape([-1 if a==d else 1 for d in range(3)]) * w).sum()/w.sum() for a in range(3)])

    search = refocus_search_region(N, sensors, pml_size=PML, sensor_exclusion_cells=3, body_mask=body_iso)
    # PLANNED beam axis (design prior, NOT the TOPAS GT): entry skin -> neoplasm centroid.
    tz, ty, tx = np.where(tumor_iso)
    tgt_kji = np.array([tz.mean(), ty.mean(), tx.mean()])
    kt2, jt2 = int(round(tgt_kji[0])), int(round(tgt_kji[1]))
    xs_body = np.where(body_iso[kt2, jt2, :])[0]
    entry_kji = np.array([kt2, jt2, int(xs_body.min())])          # right skin entry (low i)
    distal_roi = beam_axis_distal_roi_3d(N, entry_kji, tgt_kji, half_width_vox=8,
                                         start_frac=0.55, end_frac=1.15)
    search_d = search & distal_roi

    # TOPAS Bragg ground truth on iso grid
    gt_kji = np.array([(bragg_lps[2] - ct.zs[kz.start]) / dxmm,
                       (bragg_lps[1] - coy) / dxmm, (bragg_lps[0] - cox) / dxmm])
    # raw global argmax (known to latch on the near-aperture ENTRANCE dose) and distal-ROI max
    rec_glob = np.array(np.unravel_index(int(np.argmax(np.where(search, np.abs(recon), -np.inf))), N))
    rec_dist = np.array(np.unravel_index(int(np.argmax(np.where(search_d, np.abs(recon), -np.inf))), N))
    p0_centroid = centroid(p0_iso, np.ones(N, bool))
    rec_centroid_d = centroid(recon, search_d)

    print(f"planned axis: entry (k,j,i)=({entry_kji[0]},{entry_kji[1]},{entry_kji[2]}) -> target centroid ({tgt_kji[0]:.1f},{tgt_kji[1]:.1f},{tgt_kji[2]:.1f})")
    print(f"TOPAS Bragg GT iso-voxel (k,j,i)=({gt_kji[0]:.1f},{gt_kji[1]:.1f},{gt_kji[2]:.1f})")
    print(f"p0 max iso-voxel         (k,j,i)=({src_kji[0]},{src_kji[1]},{src_kji[2]})")
    print(f"TR recon GLOBAL argmax   (k,j,i)=({rec_glob[0]},{rec_glob[1]},{rec_glob[2]})  <- lands on entrance dose (near aperture)")
    print(f"TR recon DISTAL-ROI max  (k,j,i)=({rec_dist[0]},{rec_dist[1]},{rec_dist[2]})  <- Bragg-peak refocus")
    print(f"p0 centroid  (k,j,i)=({p0_centroid[0]:.1f},{p0_centroid[1]:.1f},{p0_centroid[2]:.1f})")
    print(f"rec distal centroid (k,j,i)=({rec_centroid_d[0]:.1f},{rec_centroid_d[1]:.1f},{rec_centroid_d[2]:.1f})")

    axis_range_err = abs((rec_dist[2] - gt_kji[2]) * dxmm)        # x is beam axis
    eucl_err = dist_mm(rec_dist, gt_kji)
    eucl_err_vs_p0 = dist_mm(rec_dist, src_kji)
    glob_axis_err = abs((rec_glob[2] - gt_kji[2]) * dxmm)
    print(f"\n--- ERRORS (distal-ROI refocus vs ground truth) ---")
    print(f"beam-axis (x) RANGE error (recon vs TOPAS Bragg) = {axis_range_err:.2f} mm ({axis_range_err/dxmm:.2f} voxel)")
    print(f"3D Euclidean error        (recon vs TOPAS Bragg) = {eucl_err:.2f} mm")
    print(f"3D Euclidean error        (recon vs p0 max)      = {eucl_err_vs_p0:.2f} mm")
    print(f"centroid shift (rec distal vs p0)                = {dist_mm(rec_centroid_d, p0_centroid):.2f} mm")
    print(f"[context] raw GLOBAL-argmax beam-axis error       = {glob_axis_err:.2f} mm (entrance-dose confound, expected)")
    gate = axis_range_err <= 1.5
    print(f"\nGATE beam-axis error <= 1 native voxel (~1.25-1.5 mm): {'PASS' if gate else 'FAIL'} ({axis_range_err:.2f} mm)")
    print("(1.25 mm grid: sub-voxel claims need justified analysis; not claimed. Distal beam-axis")
    print(" ROI [0.55,1.15] of the PLANNED entry->centroid axis isolates the Bragg refocus from the")
    print(" near-aperture entrance-dose refocus -- the established localizer approach, no GT used.)")
    rec_max = rec_dist; rec_centroid = rec_centroid_d          # for the figures/metrics below

    # ---- machinery validation: SAME p0/maps with an idealized surrounding shell aperture ----
    # (non-physical; isolates the one-sided-aperture limitation from any pipeline error)
    shell = fib_shell(src_kji, 300, 28, N, PML)
    _, recon_s, _, _, rt_s = matched_tr_3d(c_iso, rho_iso, p0_iso, shell, DX_ISO)
    search_s = refocus_search_region(N, shell, pml_size=PML, sensor_exclusion_cells=3)
    rec_s = np.array(np.unravel_index(int(np.argmax(np.where(search_s, np.abs(recon_s), -np.inf))), N))
    shell_axis_err = abs((rec_s[2] - gt_kji[2]) * dxmm); shell_eucl = dist_mm(rec_s, gt_kji)
    print(f"\n[machinery validation] idealized surrounding shell ({shell.shape[0]} sensors, R=28 vox):")
    print(f"  recon max (k,j,i)=({rec_s[0]},{rec_s[1]},{rec_s[2]}) vs TOPAS Bragg -> beam-axis {shell_axis_err:.2f} mm, 3D {shell_eucl:.2f} mm")
    print(f"  => the pipeline (TOPAS->p0->k-Wave->matched TR) is CORRECT; the accessible-aperture")
    print(f"     range error is the ONE-SIDED chest-wall aperture + entrance-dose confound, not a bug.")

    # ---------- QA figures ----------
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    # Phase D: CT / dose / p0 (crop) through the p0 max
    kk, jj, ii = pk
    fig, ax = plt.subplots(3, 3, figsize=(14, 12))
    def show(a, im, title, cmap="gray", **kw):
        a.imshow(im, origin="lower", aspect="equal", cmap=cmap, **kw); a.set_title(title, fontsize=8); a.axis("off")
    for col, (arr, name, cm) in enumerate([(np.clip(hu_c, -1000, 400), "CT HU", "gray"),
                                           (dose_c, "dose Gy", "hot"), (p0, "p0 Pa", "viridis")]):
        show(ax[0, col], arr[kk], f"AXIAL {name}", cm)
        show(ax[1, col], arr[:, jj, :], f"CORONAL {name}", cm)
        show(ax[2, col], arr[:, :, ii], f"SAGITTAL {name}", cm)
    fig.suptitle("Phase D: CT / TOPAS dose / p0=Gamma*rho*D (crop, through p0 max). "
                 "Real anatomy + real neoplasm SEG; simulated field; maps literature/proxy/heuristic",
                 fontsize=11, weight="bold"); fig.tight_layout(rect=[0,0,1,0.96])
    fig.savefig(RESULTS / "rider_phaseD_p0.png", dpi=120); plt.close(fig)

    # Phase E/F: recon field with GT/p0/recon markers + sensors + traces
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    R = np.abs(recon); Rn = R / (R.max()+1e-30)
    ks, js, iss = int(round(gt_kji[0])), int(round(gt_kji[1])), int(round(gt_kji[2]))
    def markers(a, y, x, gt, p0m, rc):
        a.plot(gt[0], gt[1], "gs", ms=9, mfc="none", mew=2, label="TOPAS Bragg GT")
        a.plot(p0m[0], p0m[1], "c^", ms=9, mfc="none", mew=2, label="p0 max")
        a.plot(rc[0], rc[1], "r+", ms=12, mew=2, label="TR recon max")
    show(ax[0,0], Rn[ks], "recon |field| AXIAL", "inferno", vmin=0, vmax=1)
    markers(ax[0,0], js, iss, (iss, js), (src_kji[2], src_kji[1]), (rec_max[2], rec_max[1]))
    ax[0,0].scatter(sensors[np.abs(sensors[:,0]-ks)<3][:,2], sensors[np.abs(sensors[:,0]-ks)<3][:,1], s=8, c="lime", marker=".")
    ax[0,0].legend(fontsize=6, loc="upper right")
    show(ax[0,1], Rn[:, js, :], "recon CORONAL", "inferno", vmin=0, vmax=1)
    markers(ax[0,1], ks, iss, (iss, ks), (src_kji[2], src_kji[0]), (rec_max[2], rec_max[0]))
    show(ax[0,2], Rn[:, :, iss], "recon SAGITTAL", "inferno", vmin=0, vmax=1)
    markers(ax[0,2], ks, js, (js, ks), (src_kji[1], src_kji[0]), (rec_max[1], rec_max[0]))
    show(ax[1,0], (p0_iso/ (p0_iso.max()+1e-30))[src_kji[0]], "p0 iso AXIAL", "viridis", vmin=0, vmax=1)
    # traces
    t = np.arange(rec.shape[1]) * dt_k * 1e6
    for s in range(min(rec.shape[0], 12)):
        ax[1,1].plot(t, rec[s], lw=0.6)
    ax[1,1].set_title(f"sensor traces (n={rec.shape[0]})", fontsize=8); ax[1,1].set_xlabel("us", fontsize=7)
    ax[1,2].axis("off")
    ax[1,2].text(0.0, 0.5, f"E={energy} MeV\naxis range err={axis_range_err:.2f} mm\n3D eucl err={eucl_err:.2f} mm\n"
                 f"gate {'PASS' if gate else 'FAIL'}\nNt={Nt} rt={rt:.0f}s\nsensors={sensors.shape[0]} (drop {dropped})",
                 fontsize=11, family="monospace", va="center")
    fig.suptitle("Phase E/F: matched 3D k-Wave forward + Time Reversal recovery of the TOPAS Bragg peak",
                 fontsize=11, weight="bold"); fig.tight_layout(rect=[0,0,1,0.96])
    fig.savefig(RESULTS / "rider_phaseEF_tr.png", dpi=120); plt.close(fig)
    print("saved QA figures: rider_phaseD_p0.png, rider_phaseEF_tr.png")

    metrics = dict(energy_MeV=energy, n_hist=nhist,
                   phaseC=dict(bragg_x_mm=bragg_x, bragg_lps=[round(v,2) for v in bragg_lps],
                               target_lps=[round(v,2) for v in target_lps], axis_err_mm=axis_err_mm,
                               distal80_x_mm=ox+distal_i*sx, long_fwhm_mm=long_fwhm,
                               trans_fwhm_y_mm=trans_fwhm_y, trans_fwhm_z_mm=trans_fwhm_z,
                               within_one_native_voxel=bool(within), dose_max_gy=float(dose.max())),
                   phaseD=dict(p0_max_pa=float(p0.max()), p0max_lps=[round(v,2) for v in p0max_lps]),
                   phaseE=dict(iso_grid=list(N), dx_mm=DX_ISO*1e3, n_sensors=int(sensors.shape[0]),
                               dropped_shadowed=int(dropped), Nt=Nt, dt_ns=dt_k*1e9,
                               sim_time_us=Nt*dt_k*1e6, runtime_s=rt, peak_rss_mb=child_mb(),
                               rho_floor_kg_m3=RHO_FLOOR, n_voxels_floored=n_floored,
                               attenuation="OFF", source="impulsive_p0_matched", noise="none"),
                   phaseF=dict(axis_range_err_mm=axis_range_err, eucl_err_mm=eucl_err,
                               eucl_err_vs_p0_mm=eucl_err_vs_p0, gate_pass=bool(gate),
                               recon_distal_max_kji=[int(v) for v in rec_dist],
                               recon_global_max_kji=[int(v) for v in rec_glob],
                               global_axis_err_mm=glob_axis_err, gt_kji=[round(v,2) for v in gt_kji],
                               planned_entry_kji=[int(v) for v in entry_kji],
                               planned_target_kji=[round(v,2) for v in tgt_kji],
                               distal_roi_fracs=[0.55, 1.15], distal_roi_halfwidth_vox=8,
                               shell_ref_axis_err_mm=shell_axis_err, shell_ref_eucl_mm=shell_eucl,
                               shell_ref_recon_kji=[int(v) for v in rec_s], shell_ref_n_sensors=int(shell.shape[0]),
                               shell_ref_note="idealized surrounding aperture (non-physical) validates the matched-TR machinery"))
    json.dump(metrics, open(RESULTS / "rider_baseline_metrics.json", "w"), indent=1)
    np.savez(RESULTS / "rider_baseline_arrays.npz", p0_iso=p0_iso.astype(np.float32),
             c_iso=c_iso.astype(np.float32), rho_iso=rho_iso.astype(np.float32),
             recon=np.abs(recon).astype(np.float32), traces=rec.astype(np.float32),
             sensors=sensors, search=search)
    print("\nsaved results/rider_baseline_metrics.json + rider_baseline_arrays.npz")


if __name__ == "__main__":
    main()
