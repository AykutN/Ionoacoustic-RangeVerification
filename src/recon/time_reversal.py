"""Time-reversal reconstruction: re-emit recorded sensor traces backward through an
ASSUMED medium; the wave refocuses at the thermoacoustic source (Yu et al. 2019).

The assumed medium is a DISTINCT, swappable input from the true medium that produced
the traces. For Section 1c it is validated only in the MATCHED case (assumed == true),
but it is kept as a separate object so Section 1d can perturb it -- that mismatch (the
CT->acoustic mapping uncertainty) is the actual subject of 1d, not this slice. See
docs/plans/2026-07-06-ionoacoustic-robust-probe-design.md.

Refocus geometry (why the reconstruction is read from the LAST reversed-time frame):
each sensor's recorded trace is played backward, so the sample recorded at forward time
t_end is emitted first and the sample at forward t=0 is emitted last. A contribution
emitted at reversed time tau from a sensor reaches the source after its time-of-flight
TOF; all sensors' direct-arrival samples line up at the source simultaneously at
reversed t = t_end. Hence the field refocuses on the final frame, where the injected
signals themselves are ~0 (they equal the forward traces near t=0, before the wave had
reached the sensors) -- so the refocus peak is not contaminated by the injection points.

Constrained search (`locate_refocus`): the refocus peak must be sought only inside the
patient tissue, never on the PML border or the sensor injection ring, where residual
energy accumulates. For a COMPACT source the constrained global argmax is correct. For
an EXTENDED proton track the strongest refocus sits at the entrance/plateau, not the
distal Bragg peak, so the caller MUST supply a distal ROI (directly, or via
`beam_axis_distal_roi`) and pass `search_mode="extended_track"`; the function then
refuses to fall back to a global argmax. This is the localizer fix for the real-CT
pipeline (the old 112-116 mm "error" was a 30%-tail window with no PML/interior mask).
"""
import numpy as np
import jax.numpy as jnp
from jwave.geometry import Sources
from jwave.acoustics import simulate_wave_propagation
from src.forward.jwave_forward import build_medium_and_time_axis, _xz_to_indices, _SIM
from src.source.p0_thermoacoustic import make_p0_field

# Fraction of the (reversed) time axis, measured from the end, over which to look for
# the refocus peak. The wave converges onto the source at the final frame; averaging
# the envelope over a short terminal window absorbs off-by-one numerical jitter in the
# exact refocus step without letting mid-simulation transients in.
_REFOCUS_TAIL_FRACTION = 0.05
# Cells within this many dx of an emitting sensor are excluded when locating the
# refocus peak, so a residual injection transient can never be mistaken for the source.
_SENSOR_EXCLUSION_CELLS = 4


def refocus_search_region(shape, sensors_idx, *, pml_size,
                          sensor_exclusion_cells=_SENSOR_EXCLUSION_CELLS,
                          body_mask=None, roi=None):
    """Build the boolean mask of cells the refocus search may consider (2D or 3D).

    Dimension-agnostic: `shape` may be (nx, nz) or (nx, ny, nz) and `sensors_idx` is
    (n_sensors, ndim). Each restriction is applied independently and is therefore
    independently testable:
      - PML border of width `pml_size` is excluded on every face (all 2*ndim borders),
      - a (2*sensor_exclusion_cells+1)^ndim box around every emitting sensor is excluded,
      - if `body_mask` is given, the search is confined to True (in-patient) cells,
      - if `roi` is given (e.g. a distal beam-axis window), the search is confined to it.
    """
    shape = tuple(int(s) for s in shape)
    ndim = len(shape)
    search = np.ones(shape, dtype=bool)
    p = int(pml_size)
    if p > 0:
        for d in range(ndim):
            lo = [slice(None)] * ndim; lo[d] = slice(0, p); search[tuple(lo)] = False
            hi = [slice(None)] * ndim; hi[d] = slice(shape[d] - p, shape[d]); search[tuple(hi)] = False
    r = int(sensor_exclusion_cells)
    for s in np.asarray(sensors_idx, dtype=int):
        box = tuple(slice(max(int(s[d]) - r, 0), int(s[d]) + r + 1) for d in range(ndim))
        search[box] = False
    if body_mask is not None:
        search &= np.asarray(body_mask, dtype=bool)
    if roi is not None:
        search &= np.asarray(roi, dtype=bool)
    return search


def beam_axis_distal_roi(shape, beam_entry_xz, bragg_xz, dx, *, half_width_m,
                         distal_start_frac=0.55, distal_end_frac=1.15):
    """Boolean (nx, nz) ROI: a band of half-width `half_width_m` around the beam axis
    (entry -> Bragg line), restricted to the DISTAL segment
    [distal_start_frac, distal_end_frac] of the entry->Bragg distance.

    This materializes the 'beam axis + distal search interval' constraint the caller may
    supply for extended-track localization, so the search cannot latch onto the brighter
    entrance/plateau refocus. Pure geometry -- no patient data. Coordinates are (x, z)
    meters; the returned mask is indexed [ix, iz] like the reconstructed field.
    """
    nx, nz = shape
    entry = np.asarray(beam_entry_xz, dtype=float) / dx     # (ix, iz) fractional cells
    bragg = np.asarray(bragg_xz, dtype=float) / dx
    axis = bragg - entry
    length = float(np.hypot(*axis))
    if length < 1e-9:
        raise ValueError("beam entry and Bragg point coincide; cannot define a beam axis")
    u = axis / length                                       # unit vector along the beam
    ii, jj = np.mgrid[0:nx, 0:nz]
    rel_i = ii - entry[0]
    rel_j = jj - entry[1]
    along = rel_i * u[0] + rel_j * u[1]                     # signed distance along axis
    perp = np.abs(rel_i * (-u[1]) + rel_j * u[0])          # perpendicular distance
    half_w = half_width_m / dx
    return (perp <= half_w) & (along >= distal_start_frac * length) & \
           (along <= distal_end_frac * length)


def locate_refocus(field, sensors_idx, *, dx, pml_size, body_mask=None, roi=None,
                   search_mode="point", tail_fraction=_REFOCUS_TAIL_FRACTION,
                   sensor_exclusion_cells=_SENSOR_EXCLUSION_CELLS):
    """Locate the source refocus in a reversed-time TR field, under a constrained search.

    Parameters
    ----------
    field : (nt, nx, nz) reversed-time reconstructed pressure.
    sensors_idx : (n_sensors, 2) integer grid indices of the emitting sensors.
    dx : grid spacing (m).
    pml_size : PML thickness in cells; excluded on all four borders.
    body_mask, roi : optional (nx, nz) boolean restrictions (see refocus_search_region).
    search_mode : "point" | "extended_track".
        "point" : constrained global argmax of the terminal-window envelope (correct for
            a compact source).
        "extended_track" : REQUIRES `roi` (a distal Bragg ROI / beam-axis window). The
            extended proton track refocuses most strongly at the entrance, so a global
            argmax would be wrong; this mode raises if no ROI is supplied rather than
            silently returning the entrance peak.

    Returns
    -------
    dict: est_ix, est_iz (int cell indices), est_xz (2, meters), refocus_env (nx, nz),
          refocus_peak (float, coherent focus amplitude at the peak), search_mask (nx, nz).
    """
    if search_mode not in ("point", "extended_track"):
        raise ValueError(f"unknown search_mode {search_mode!r}; use 'point' or 'extended_track'")
    if search_mode == "extended_track" and roi is None:
        raise ValueError(
            "search_mode='extended_track' requires a distal ROI or beam-axis constraint "
            "(pass `roi=` directly or via beam_axis_distal_roi); refusing to fall back to "
            "a global argmax on an extended proton-track source")

    field = np.asarray(field)
    nt, nx, nz = field.shape
    tail_start = max(nt - int(np.ceil(tail_fraction * nt)), 0)
    refocus_env = np.max(np.abs(field[tail_start:]), axis=0)  # (nx, nz)

    search = refocus_search_region((nx, nz), sensors_idx, pml_size=pml_size,
                                   sensor_exclusion_cells=sensor_exclusion_cells,
                                   body_mask=body_mask, roi=roi)
    if not search.any():
        raise ValueError("refocus search region is empty after PML/sensor/body/ROI masking")

    masked = np.where(search, refocus_env, -np.inf)
    eix, eiz = np.unravel_index(int(np.argmax(masked)), masked.shape)
    return {
        "est_ix": int(eix),
        "est_iz": int(eiz),
        "est_xz": np.array([eix * dx, eiz * dx]),
        "refocus_env": refocus_env,
        "refocus_peak": float(refocus_env[eix, eiz]),
        "search_mask": search,
    }


def run_time_reversal(traces, t, sensors_xz, assumed_rho_field=None, assumed_c_field=None,
                      *, true_xz=None, body_mask=None, roi=None, search_mode="point"):
    """Reconstruct the thermoacoustic source by back-propagating time-reversed traces.

    Parameters
    ----------
    traces : ndarray (n_sensors, n_time)  forward-recorded pressure at each sensor.
    t : ndarray (n_time,)  forward sample times. Used to preserve PHYSICAL arrival
        times when resampling onto the assumed medium's (possibly different) time grid.
    sensors_xz : (n_sensors, 2)  sensor (x, z) meter coordinates.
    assumed_rho_field, assumed_c_field : optional (nx, nz) arrays for a heterogeneous
        ASSUMED medium used for back-propagation. Homogeneous water if omitted.
    true_xz : optional (x, z) meters of the true source, used only to report
        recon_error_m. Defaults to the Slice-1 phantom p0 peak for backward compatibility;
        pass it explicitly for any other source (e.g. a TOPAS Bragg peak).
    body_mask, roi, search_mode : forwarded to `locate_refocus` to constrain the refocus
        search. For an extended proton track pass `search_mode="extended_track"` with a
        distal `roi`.

    Returns
    -------
    dict with keys: field (nt, nx, nz), refocus_env (nx, nz), refocus_peak, est_xz (2,),
    true_xz (2,), recon_error_m (float), search_mask (nx, nz).
    """
    traces = np.asarray(traces, dtype=float)
    t = np.asarray(t, dtype=float)
    dx = _SIM["grid"]["dx_m"]

    domain, medium, time_axis = build_medium_and_time_axis(assumed_rho_field, assumed_c_field)
    dt_assumed = float(time_axis.dt)
    nt = int(time_axis.t_end / dt_assumed) + 1

    # Reverse AND resample in one step, preserving physical arrival times. The assumed
    # back-propagation runs on its own time grid tau_k = k * dt_assumed (k=0..nt-1); the
    # reversed physical time it corresponds to is t_last - tau_k, so the signal injected
    # at step k is the recorded trace sampled there. When the assumed and forward media
    # match (dt_assumed == dt, same nt), t_last - k*dt lands on the recorded knots and
    # np.interp reproduces the plain reversed traces (matched case preserved to within
    # interpolation tolerance). Both media share the same water-speed t_end, so the
    # assumed grid spans the full recorded duration [t[0], t_last]. Samples outside the
    # recorded span are zero-filled (left/right below).
    t_last = float(t[-1])
    tau = np.arange(nt) * dt_assumed
    query = t_last - tau  # physical times, descending from t_last toward ~0
    sig = np.empty((traces.shape[0], nt), dtype=float)
    for i in range(traces.shape[0]):
        sig[i] = np.interp(query, t, traces[i], left=0.0, right=0.0)

    idx = _xz_to_indices(sensors_xz, dx)
    positions = (jnp.asarray(idx[:, 0]), jnp.asarray(idx[:, 1]))
    sources = Sources(positions=positions, signals=jnp.asarray(sig),
                      dt=float(time_axis.dt), domain=domain)

    field_fs = simulate_wave_propagation(medium, time_axis, sources=sources, sensors=None)
    field = np.squeeze(np.asarray(field_fs.on_grid), axis=-1)  # (nt, nx, nz)

    loc = locate_refocus(field, idx, dx=dx, pml_size=_SIM["pml_size"],
                         body_mask=body_mask, roi=roi, search_mode=search_mode)
    est_xz = loc["est_xz"]

    if true_xz is None:
        p0, meta = make_p0_field()
        tix, tiz = np.unravel_index(int(np.argmax(p0)), p0.shape)
        true_xz = np.array([tix * meta["dx"], tiz * meta["dx"]])
    else:
        true_xz = np.asarray(true_xz, dtype=float)

    recon_error_m = float(np.linalg.norm(est_xz - true_xz))
    return {
        "field": field,
        "refocus_env": loc["refocus_env"],
        "refocus_peak": loc["refocus_peak"],
        "est_xz": est_xz,
        "true_xz": true_xz,
        "recon_error_m": recon_error_m,
        "search_mask": loc["search_mask"],
    }
