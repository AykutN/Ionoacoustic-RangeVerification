"""Anatomically complete RIDER acoustic-domain construction."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from src.maps.hu_to_acoustic import TISSUE_HU_MAX


@dataclass(frozen=True)
class DomainDefinition:
    name: str
    bounds_zyx: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    native_shape_zyx: tuple[int, int, int]
    isotropic_shape_zyx: tuple[int, int, int]
    origin_xyz_mm: tuple[float, float, float]
    extent_xyz_mm: tuple[float, float, float]
    margin_mm: float
    padded_faces: tuple[str, ...]
    lattice_parent: str | None = None

    @property
    def native_slices(self):
        if self.padded_faces:
            raise ValueError("padded domains require extract_domain")
        return tuple(slice(lower, upper + 1) for lower, upper in self.bounds_zyx)


def extract_domain(array, domain, *, fill_value):
    """Extract a possibly out-of-scan domain and fill exterior voxels."""
    array = np.asarray(array)
    output = np.full(domain.native_shape_zyx, fill_value, dtype=array.dtype)
    source_slices = []
    destination_slices = []
    for (lower, upper), size in zip(domain.bounds_zyx, array.shape):
        source_lower = max(0, lower)
        source_upper = min(size - 1, upper)
        if source_lower > source_upper:
            raise ValueError("domain does not intersect the source array")
        source_slices.append(slice(source_lower, source_upper + 1))
        destination_lower = source_lower - lower
        destination_slices.append(slice(
            destination_lower,
            destination_lower + source_upper - source_lower + 1,
        ))
    output[tuple(destination_slices)] = array[tuple(source_slices)]
    return output


def thoracic_bone_cage(hu, body, lung, spacing_zyx_mm, *, max_lung_distance_mm):
    """Return HU-derived bone close enough to either lung to belong to the cage."""
    hu = np.asarray(hu, dtype=float)
    body = np.asarray(body, dtype=bool)
    lung = np.asarray(lung, dtype=bool)
    if not (hu.shape == body.shape == lung.shape):
        raise ValueError("hu, body and lung must share one shape")
    if not lung.any():
        raise ValueError("lung mask is empty")
    distance_mm = distance_transform_edt(
        ~lung, sampling=tuple(float(value) for value in spacing_zyx_mm)
    )
    bone = body & (hu > TISSUE_HU_MAX)
    return bone & (distance_mm <= float(max_lung_distance_mm))


def acoustic_margin_mm(*, pml_cells, grid_spacing_mm, wavelengths,
                       reference_speed_m_s, reference_frequency_hz):
    wavelength_mm = (
        float(reference_speed_m_s) / float(reference_frequency_hz) * 1000.0
    )
    return (
        int(pml_cells) * float(grid_spacing_mm)
        + float(wavelengths) * wavelength_mm
    )


def domain_definition_from_bounds(
        name, ct, bounds, *, grid_spacing_mm, margin_mm=0.0):
    native_shape = tuple(upper - lower + 1 for lower, upper in bounds)
    sz = abs(float(ct.spacing_xyz_mm[2]))
    sy = float(ct.spacing_xyz_mm[1])
    sx = float(ct.spacing_xyz_mm[0])
    extent_xyz = (
        (native_shape[2] - 1) * sx,
        (native_shape[1] - 1) * sy,
        (native_shape[0] - 1) * sz,
    )
    factors = (sz / grid_spacing_mm, sy / grid_spacing_mm, sx / grid_spacing_mm)
    isotropic_shape = tuple(
        int(round(native * factor))
        for native, factor in zip(native_shape, factors)
    )
    z0, y0, x0 = (axis[0] for axis in bounds)
    z_step = float(np.median(np.diff(ct.zs)))
    origin = (
        float(ct.origin_xyz_mm[0] + x0 * sx),
        float(ct.origin_xyz_mm[1] + y0 * sy),
        float(ct.zs[0] + z0 * z_step),
    )
    limits = tuple(size - 1 for size in ct.hu.shape)
    face_names = (("z_min", "z_max"), ("y_min", "y_max"), ("x_min", "x_max"))
    padded = []
    for (lower, upper), limit, names in zip(bounds, limits, face_names):
        if lower < 0:
            padded.append(names[0])
        if upper > limit:
            padded.append(names[1])
    return DomainDefinition(
        name=name,
        bounds_zyx=tuple(tuple(int(value) for value in axis) for axis in bounds),
        native_shape_zyx=tuple(int(value) for value in native_shape),
        isotropic_shape_zyx=tuple(int(value) for value in isotropic_shape),
        origin_xyz_mm=origin,
        extent_xyz_mm=tuple(float(value) for value in extent_xyz),
        margin_mm=float(margin_mm),
        padded_faces=tuple(padded),
    )


def complete_domain_definition(ct, lung, cage, *, grid_spacing_mm, margin_mm):
    """Bound both lungs and the thoracic cage, then add the frozen margin."""
    support = np.asarray(lung, dtype=bool) | np.asarray(cage, dtype=bool)
    if not support.any():
        raise ValueError("complete-domain support is empty")
    coordinates = np.where(support)
    spacing_zyx = (
        abs(float(ct.spacing_xyz_mm[2])),
        float(ct.spacing_xyz_mm[1]),
        float(ct.spacing_xyz_mm[0]),
    )
    bounds = []
    for coordinate, spacing in zip(coordinates, spacing_zyx):
        padding = int(np.ceil(float(margin_mm) / spacing))
        bounds.append((
            int(coordinate.min()) - padding,
            int(coordinate.max()) + padding,
        ))
    return domain_definition_from_bounds(
        "complete", ct, tuple(bounds),
        grid_spacing_mm=grid_spacing_mm, margin_mm=margin_mm,
    )


def expanded_domain_definition(ct, domain, *, grid_spacing_mm, volume_factor):
    """Expand a domain on its existing isotropic lattice."""
    if volume_factor <= 1.0:
        raise ValueError("volume_factor must exceed one")
    linear_factor = float(volume_factor) ** (1.0 / 3.0)
    target_shape = tuple(
        int(np.ceil(size * linear_factor))
        for size in domain.isotropic_shape_zyx
    )
    before = tuple(
        (target - size) // 2
        for target, size in zip(target_shape, domain.isotropic_shape_zyx)
    )
    dx = float(grid_spacing_mm)
    ox, oy, oz = domain.origin_xyz_mm
    origin = (
        ox - before[2] * dx,
        oy - before[1] * dx,
        oz - before[0] * dx,
    )
    extent = (
        (target_shape[2] - 1) * dx,
        (target_shape[1] - 1) * dx,
        (target_shape[0] - 1) * dx,
    )
    return DomainDefinition(
        name="expanded_aligned_50pct",
        bounds_zyx=domain.bounds_zyx,
        native_shape_zyx=domain.native_shape_zyx,
        isotropic_shape_zyx=target_shape,
        origin_xyz_mm=tuple(float(value) for value in origin),
        extent_xyz_mm=tuple(float(value) for value in extent),
        margin_mm=domain.margin_mm,
        padded_faces=(
            "z_min", "z_max", "y_min", "y_max", "x_min", "x_max"
        ),
        lattice_parent=domain.name,
    )


def lps_to_isotropic_kji(lps_xyz_mm, domain, grid_spacing_mm):
    x, y, z = (float(value) for value in lps_xyz_mm)
    ox, oy, oz = domain.origin_xyz_mm
    dx = float(grid_spacing_mm)
    return np.array([(z - oz) / dx, (y - oy) / dx, (x - ox) / dx])


def isotropic_kji_to_lps(kji, domain, grid_spacing_mm):
    k, j, i = (float(value) for value in kji)
    ox, oy, oz = domain.origin_xyz_mm
    dx = float(grid_spacing_mm)
    return np.array([ox + i * dx, oy + j * dx, oz + k * dx])
