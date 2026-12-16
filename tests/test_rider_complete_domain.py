import numpy as np

from src.data.rider_complete_domain import (
    acoustic_margin_mm,
    complete_domain_definition,
    expanded_domain_definition,
    extract_domain,
    isotropic_kji_to_lps,
    lps_to_isotropic_kji,
    thoracic_bone_cage,
)


class _CT:
    def __init__(self):
        self.hu = np.zeros((9, 20, 30), dtype=float)
        self.spacing_xyz_mm = (1.0, 1.0, 2.0)
        self.origin_xyz_mm = (-10.0, -20.0, -8.0)
        self.zs = np.arange(9) * 2.0 - 8.0


def test_margin_adds_pml_and_wavelengths():
    margin = acoustic_margin_mm(
        pml_cells=10, grid_spacing_mm=1.25, wavelengths=2,
        reference_speed_m_s=1540, reference_frequency_hz=70000,
    )
    assert np.isclose(margin, 56.5)


def test_thoracic_cage_excludes_remote_bone():
    hu = np.zeros((5, 9, 9))
    body = np.ones_like(hu, dtype=bool)
    lung = np.zeros_like(body)
    lung[2, 4, 4] = True
    hu[2, 4, 6] = 500.0
    hu[2, 0, 0] = 500.0
    cage = thoracic_bone_cage(
        hu, body, lung, (1.0, 1.0, 1.0), max_lung_distance_mm=3.0
    )
    assert cage[2, 4, 6]
    assert not cage[2, 0, 0]


def test_complete_domain_contains_support_and_pads_past_ct():
    ct = _CT()
    lung = np.zeros_like(ct.hu, dtype=bool)
    cage = np.zeros_like(lung)
    lung[2:7, 5:10, 8:15] = True
    cage[1:8, 4:11, 7:16] = True
    domain = complete_domain_definition(
        ct, lung, cage, grid_spacing_mm=1.0, margin_mm=3.0
    )
    assert domain.bounds_zyx == ((-1, 9), (1, 13), (4, 18))
    assert "z_min" in domain.padded_faces and "z_max" in domain.padded_faces
    extracted = extract_domain(lung | cage, domain, fill_value=False)
    assert extracted.sum() == (lung | cage).sum()
    assert extracted.shape == domain.native_shape_zyx


def test_coordinate_roundtrip_and_expanded_definition():
    ct = _CT()
    lung = np.zeros_like(ct.hu, dtype=bool)
    cage = np.zeros_like(lung)
    lung[2:7, 5:10, 8:15] = True
    complete = complete_domain_definition(
        ct, lung, cage, grid_spacing_mm=1.0, margin_mm=3.0
    )
    expanded = expanded_domain_definition(
        ct, complete, grid_spacing_mm=1.0, volume_factor=1.5
    )
    lps = np.array([2.0, -7.0, 4.0])
    kji = lps_to_isotropic_kji(lps, expanded, 1.0)
    assert np.allclose(isotropic_kji_to_lps(kji, expanded, 1.0), lps)
    isotropic_ratio = (
        np.prod(expanded.isotropic_shape_zyx)
        / np.prod(complete.isotropic_shape_zyx)
    )
    assert expanded.lattice_parent == "complete"
    assert isotropic_ratio >= 1.5
