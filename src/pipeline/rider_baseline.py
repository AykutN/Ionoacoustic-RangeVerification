"""RIDER main-case baseline pipeline helpers: TOPAS dose -> p0 -> acoustic maps -> sensors.

Reusable, unit-checked building blocks for the first end-to-end matched baseline. The heavy
orchestration (k-Wave forward + matched TR + figures) lives in
experiments/rider_maincase_baseline.py. Nothing here modifies the patient-100 module
(src/dose/topas_patient.py) or the production HU->acoustic map (src/maps/hu_to_acoustic.py).
"""
from __future__ import annotations
import numpy as np
from src.maps.hu_to_acoustic import hu_to_acoustic

# External acoustic COUPLING medium (water/gel) -- a SIMULATION CONSTRUCT, not anatomy.
COUPLING_C = 1500.0
COUPLING_RHO = 1000.0
DEFAULT_GAMMA_TISSUE = 0.20            # matches src.dose.topas_patient.DEFAULT_GAMMA_TISSUE


def load_dose_gy(bin_path, shape_zyx, dtype=np.float64) -> np.ndarray:
    """TOPAS DoseToMedium binary -> [z,y,x] dose in Gy (X fastest). Read-only-safe copy."""
    raw = np.fromfile(bin_path, dtype=dtype)
    n = int(np.prod(shape_zyx))
    if raw.size != n:
        raise ValueError(f"dose size {raw.size} != prod{shape_zyx}={n}")
    return raw.reshape(shape_zyx).astype(np.float64)


def build_p0(dose_gy, rho_kg_m3, body_mask, *, gamma=DEFAULT_GAMMA_TISSUE) -> np.ndarray:
    """Thermoacoustic source p0 = Gamma * rho * D, forced to zero outside the body.

    UNITS (verified): D [Gy = J/kg] * rho [kg/m^3] = [J/m^3 = Pa]; Gamma is dimensionless,
    so p0 is in Pa. The body guard prevents an out-of-body dose artefact (or the external
    coupling medium) from ever becoming an acoustic source.
    """
    dose_gy = np.asarray(dose_gy, float)
    rho_kg_m3 = np.asarray(rho_kg_m3, float)
    body_mask = np.asarray(body_mask, bool)
    if not (dose_gy.shape == rho_kg_m3.shape == body_mask.shape):
        raise ValueError("shape mismatch dose/rho/body")
    if np.any(dose_gy < 0):
        raise ValueError("negative dose")
    p0 = gamma * rho_kg_m3 * dose_gy          # [J/m^3 = Pa]
    p0[~body_mask] = 0.0
    return p0


def coupling_acoustic_maps(hu, body_mask):
    """CT-derived acoustic maps on the given grid; OUTSIDE the body -> water/gel coupling.

    Returns (c, rho, alpha0, alpha_y). Inside body: production hu_to_acoustic (soft tissue /
    lung / bone / internal air = real anatomy w/ literature/proxy/heuristic acoustics).
    Outside body: COUPLING medium (c=1500, rho=1000, alpha=0) -- SIMULATION CONSTRUCT.
    """
    hu = np.asarray(hu, float); body_mask = np.asarray(body_mask, bool)
    props = hu_to_acoustic(hu)
    c = np.where(body_mask, props.sound_speed, COUPLING_C).astype(np.float64)
    rho = np.where(body_mask, props.density, COUPLING_RHO).astype(np.float64)
    a0 = np.where(body_mask, props.alpha0_db_cm_MHz, 0.0).astype(np.float64)
    ay = np.where(body_mask, props.alpha_power_y, 1.0).astype(np.float64)
    return c, rho, a0, ay


def resample_to_isotropic(vol, spacing_zyx, dx, order=1):
    """Resample a [z,y,x] volume to an isotropic dx grid (scipy zoom). order=0 for masks."""
    from scipy.ndimage import zoom
    sz, sy, sx = spacing_zyx
    factors = (sz / dx, sy / dx, sx / dx)
    out = zoom(np.asarray(vol, float), factors, order=order)
    return out


def beam_axis_distal_roi_3d(shape, entry_kji, target_kji, *, half_width_vox,
                            start_frac=0.55, end_frac=1.15):
    """Boolean [z,y,x] ROI: a cylinder of radius `half_width_vox` around the beam axis
    (entry -> target line, voxel coords (k,j,i)), restricted to the DISTAL segment
    [start_frac, end_frac] of the entry->target distance.

    For an EXTENDED proton-track source the entrance/plateau dose sits near the chest-wall
    aperture and dominates a raw TR argmax (documented). Restricting the refocus search to
    the distal band isolates the Bragg-peak refocus. The axis is the PLANNED entry->target
    line (a design prior), NOT the TOPAS Bragg ground truth. Pure geometry; N-D safe for 3D.
    """
    shape = tuple(int(s) for s in shape)
    e = np.asarray(entry_kji, float); t = np.asarray(target_kji, float)
    axis = t - e; L = float(np.linalg.norm(axis))
    if L < 1e-9:
        raise ValueError("entry and target coincide; cannot define a beam axis")
    u = axis / L
    grids = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    rel = [grids[d] - e[d] for d in range(len(shape))]
    along = sum(rel[d] * u[d] for d in range(len(shape)))
    perp2 = sum(rel[d] ** 2 for d in range(len(shape))) - along ** 2
    perp = np.sqrt(np.clip(perp2, 0, None))
    return (perp <= half_width_vox) & (along >= start_frac * L) & (along <= end_frac * L)


def bone_shadowed(sensor_ij_k, target_kji, bone_mask):
    """True if the straight line from a sensor voxel to the target crosses any bone voxel.

    sensor_ij_k and target_kji are (k,j,i) voxel tuples in the SAME [z,y,x] grid as bone_mask.
    """
    s = np.array(sensor_ij_k, float); t = np.array(target_kji, float)
    n = int(np.linalg.norm(t - s)) * 2 + 2
    pts = np.round(s[None] + (t - s)[None] * np.linspace(0, 1, n)[:, None]).astype(int)
    kk, jj, ii = pts[:, 0], pts[:, 1], pts[:, 2]
    ok = (kk >= 0) & (kk < bone_mask.shape[0]) & (jj >= 0) & (jj < bone_mask.shape[1]) & \
         (ii >= 0) & (ii < bone_mask.shape[2])
    return bool(bone_mask[kk[ok], jj[ok], ii[ok]].any())


def baseline_sensor_surface(body_mask, bone_mask, target_kji, *, arc_center_deg=180.0,
                            arc_deg=150.0, z_half=32, pml=10, max_sensors=80):
    """Fixed, NON-optimized baseline sensor arc on the accessible chest-wall skin.

    A single flat one-sided patch cannot focus a Time-Reversal reconstruction in DEPTH
    (range) -- angular coverage is required. This places sensors on the body-surface (skin)
    over an accessible ANGULAR ARC around the target in the axial (x-y) plane, across a
    z band, then DROPS rib-shadowed sites (line-of-sight to target crosses bone) and sites
    in the PML margin, and subsamples to `max_sensors`.

    Axial angle theta = atan2(j - jt, i - it) in degrees; arc = arc_center_deg +/- arc_deg/2.
    Default center 180 deg points toward decreasing i (patient right / lateral); the +/-75 deg
    arc spans right-anterolateral to right-posterolateral chest wall -- a realistic accessible
    probe surface, still NOT optimized. Returns (sensors_kji [n,3] int, dropped_shadowed int).
    """
    from scipy.ndimage import binary_erosion
    nz, ny, nx = body_mask.shape
    kt, jt, it = target_kji
    skin = body_mask & ~binary_erosion(body_mask, iterations=1)
    lo, hi = arc_center_deg - arc_deg / 2.0, arc_center_deg + arc_deg / 2.0
    cand = []
    dropped = 0
    ks = range(max(pml, kt - z_half), min(nz - pml, kt + z_half + 1))
    for k in ks:
        js, iis = np.where(skin[k])
        for j, i in zip(js, iis):
            if not (pml <= j < ny - pml and pml <= i < nx - pml):
                continue
            theta = np.degrees(np.arctan2(int(j) - jt, int(i) - it)) % 360.0
            d = (theta - (arc_center_deg % 360.0) + 180.0) % 360.0 - 180.0    # signed dist to center
            if abs(d) > arc_deg / 2.0:
                continue
            if bone_shadowed((k, int(j), int(i)), (kt, jt, it), bone_mask):
                dropped += 1
                continue
            cand.append((k, int(j), int(i)))
    cand = np.unique(np.array(cand, int), axis=0) if cand else np.zeros((0, 3), int)
    if cand.shape[0] > max_sensors:
        sel = np.linspace(0, cand.shape[0] - 1, max_sensors).round().astype(int)
        cand = cand[np.unique(sel)]
    return cand, dropped


def full_skin_surface(body_mask, bone_mask, target_kji, *, z_half=64, pml=10,
                      max_sensors=900):
    """Record the WHOLE accessible skin surface (full 360 deg) and FLAG rib shadowing
    instead of deleting it.

    Unlike `baseline_sensor_surface`, which commits to one 150 deg arc and silently
    drops bone-occluded sites, this keeps every valid skin voxel and returns a boolean
    `rib_shadowed` flag plus the axial angle per sensor. Arc width and accessibility
    become POST-PROCESSING choices on a single recorded set, so a 150/210/270/360 deg
    sweep -- or a different rib-shadow policy -- needs no new k-Wave forward.

    Recording extra sensors is essentially free: measured 90 vs 3000 sensors on an
    identical domain differ by 0.2% in runtime, because k-Wave computes the wavefield
    over the whole domain regardless and the mask is only a per-timestep extraction.

    Returns (sensors_kji [n,3] int, rib_shadowed [n] bool, theta_deg [n] float),
    ordered by axial angle then z so downstream slicing is contiguous.
    """
    from scipy.ndimage import binary_erosion
    nz, ny, nx = body_mask.shape
    kt, jt, it = target_kji
    skin = body_mask & ~binary_erosion(body_mask, iterations=1)
    cand = []
    ks = range(max(pml, kt - z_half), min(nz - pml, kt + z_half + 1))
    for k in ks:
        js, iis = np.where(skin[k])
        for j, i in zip(js, iis):
            if not (pml <= j < ny - pml and pml <= i < nx - pml):
                continue
            cand.append((k, int(j), int(i)))
    if not cand:
        return np.zeros((0, 3), int), np.zeros(0, bool), np.zeros(0, float)
    cand = np.unique(np.array(cand, int), axis=0)

    # Subsample BEFORE the (expensive) shadow test, evenly in angle-then-z order so the
    # retained set stays uniformly distributed around the full circumference.
    theta = np.degrees(np.arctan2(cand[:, 1] - jt, cand[:, 2] - it)) % 360.0
    order = np.lexsort((cand[:, 0], theta))
    cand, theta = cand[order], theta[order]
    if cand.shape[0] > max_sensors:
        sel = np.unique(np.linspace(0, cand.shape[0] - 1, max_sensors).round().astype(int))
        cand, theta = cand[sel], theta[sel]

    shadowed = np.array([
        bone_shadowed(tuple(s), (kt, jt, it), bone_mask) for s in cand
    ], dtype=bool)
    return cand, shadowed, theta


def rib_shadowed_contrast_surface(body_mask, bone_mask, target_kji, *,
                                  arc_center_deg=180.0, arc_deg=150.0,
                                  z_half=32, pml=10, max_sensors=80):
    """Non-clinical contrast array containing only rib-shadowed surface sites."""
    from scipy.ndimage import binary_erosion

    nz, ny, nx = body_mask.shape
    kt, jt, it = target_kji
    skin = body_mask & ~binary_erosion(body_mask, iterations=1)
    candidates = []
    ks = range(max(pml, int(kt) - z_half), min(nz - pml, int(kt) + z_half + 1))
    for k in ks:
        js, iis = np.where(skin[k])
        for j, i in zip(js, iis):
            if not (pml <= j < ny - pml and pml <= i < nx - pml):
                continue
            theta = np.degrees(np.arctan2(int(j) - jt, int(i) - it)) % 360.0
            distance = (theta - (arc_center_deg % 360.0) + 180.0) % 360.0 - 180.0
            if abs(distance) > arc_deg / 2.0:
                continue
            if bone_shadowed((k, int(j), int(i)), (kt, jt, it), bone_mask):
                candidates.append((k, int(j), int(i)))
    candidates = (
        np.unique(np.asarray(candidates, dtype=int), axis=0)
        if candidates else np.zeros((0, 3), dtype=int)
    )
    if len(candidates) > max_sensors:
        selected = np.linspace(0, len(candidates) - 1, max_sensors).round().astype(int)
        candidates = candidates[np.unique(selected)]
    return candidates
