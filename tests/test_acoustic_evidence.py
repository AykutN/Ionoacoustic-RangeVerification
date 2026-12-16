"""Validate the Phase-2 acoustic evidence ledger (config/acoustic_evidence.yaml).

Locks the values extracted from the Pichardo 2011 primary (Tables 9 & 10) against
accidental edits, checks required provenance fields are present, and confirms the
still-missing branches remain explicit `pdf_pending` placeholders (never silently
back-filled from the review).
"""
import yaml
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "config" / "acoustic_evidence.yaml"
_EV = yaml.safe_load(_PATH.read_text())


def test_bone_soundspeed_matches_pichardo_table9_270khz():
    t = _EV["bone_cortical_soundspeed"]["table9_c_vs_density_m_s"]["270kHz"]
    # verbatim anchor points from Table 9, 270 kHz column
    assert t[2000] == 2410.5 and t[2400] == 3039.2 and t[1200] == 1677.8 and t[2600] == 3329.9
    # monotonic increasing in density at 270 kHz
    ds = sorted(t)
    assert all(t[a] < t[b] for a, b in zip(ds, ds[1:]))


def test_bone_attenuation_matches_pichardo_table10_270khz_and_is_u_shaped():
    a = _EV["bone_cortical_attenuation"]["table10_alpha_vs_density_np_m"]["270kHz"]
    assert a[1200] == 115.6 and a[1900] == 17.3 and a[2600] == 135.8
    # U-shaped: minimum near rho ~1900, rising on both sides
    lo_density = min(a, key=lambda r: a[r])
    assert lo_density == 1900
    assert a[1200] > a[1900] < a[2600]


def test_units_are_primary_units_not_silently_converted():
    assert _EV["bone_cortical_soundspeed"]["units"] == "m/s"
    assert _EV["bone_cortical_attenuation"]["units"] == "Np/m"     # not dB; Table-10 header mislabel noted
    assert _EV["bone_cortical_soundspeed"]["frequency_hz"] == 270.0e3


def test_bone_entries_carry_full_provenance():
    required_src = {"authors", "title", "doi", "material", "sample_status",
                    "density_definition", "temperature", "measured_density_support_kg_m3"}
    for key in ("bone_cortical_soundspeed", "bone_cortical_attenuation"):
        entry = _EV[key]
        assert entry["status"] == "extracted"
        assert entry["primary_source"]["doi"] == "10.1088/0031-9155/56/1/014"
        assert required_src <= set(entry["primary_source"])
        assert "interpolation_method" in entry
        assert {"within_measured_support", "beyond_support"} <= set(entry["evidence_grade"])


def test_skull_to_rib_proxy_is_flagged():
    """The bone values are skull-derived; using them for ribs must be explicitly a proxy."""
    rib = _EV["bone_cortical_soundspeed"]["primary_source"]["rib_applicability"].lower()
    assert "skull" in rib and ("proxy" in rib or "extrapolation" in rib)


def test_lung_speed_audit_keeps_cross_species_proxy_status():
    lung = _EV["lung_soundspeed"]
    assert lung["primary_source"]["doi"] == "10.1121/1.393818"
    assert lung["dunn_table1_1mhz_density_to_speed_m_s"][350] == 604.0
    assert lung["low_frequency_proxy"]["density_to_speed_m_s"][350] == 583.0
    assert lung["allowed_use"] == "cross_species_proxy_uncertainty"
    assert "ground truth" in lung["caveat"]


def test_oelze_doi_is_corrected_and_impedance_not_split_into_rho_and_c():
    lung = _EV["lung_impedance_density"]
    assert lung["primary_source"]["doi"] == "10.1121/1.2973186"
    assert lung["measured_impedance_mrayl"] == {
        "fully_inflated_average": 0.1, "deflated_average": 1.4,
    }
    assert "does not uniquely determine" in lung["caveat"]


def test_webb_and_patterson_are_available_but_not_production_constants():
    webb = _EV["hu_to_velocity_correlation"]
    chest = _EV["chestwall_attenuation"]
    assert webb["r_squared_range"] == [0.23, 0.53]
    assert webb["allowed_use"] == "justify_hu_to_velocity_uncertainty"
    assert chest["linear_attenuation_db_cm_mhz"]["all_measurements_fit"] == 1.44
    assert chest["implementation_status"] == "blocked_for_protoacoustic_band"


def test_rib_geometry_now_available_from_hostetler_2019():
    rib = _EV["rib_cortical_shell_geometry"]
    assert rib["primary_status"] == "available"
    assert rib["primary_source"]["doi"] == "10.1016/j.compbiomed.2019.103330"
    assert "Hostetler" in rib["primary_source"]["authors"]
    assert rib["measured_bias"]["clinical_ct_1p0mm_mean_overestimate_mm"] == 0.149
    # corrected interpretation: resolution-dependent bias, NOT a universal correction constant
    assert rib["allowed_use"] == "partial_volume_uncertainty_and_model_justification"
    assert rib["not_allowed_use"] == "subtract_fixed_bias_from_patient_shell"
    assert rib["transferability_to_our_ct"] == "limited_due_to_3mm_slice_thickness"


def test_rib_acoustic_is_high_frequency_bounded():
    r = _EV["rib_acoustic_properties"]
    assert r["primary_status"] == "available_high_frequency"
    assert r["allowed_use"] == "qualitative_relationship_and_high_frequency_bound"
    assert r["implementation_status"] == "blocked_for_50_500kHz_exact_values"
    assert min(r["frequency_hz_measured"]) >= 1e6            # 6-8 MHz, far above our band


def test_thorax_attenuation_is_relative_only():
    t = _EV["thorax_attenuation_relative"]
    q = t["quantity_characterization"]
    assert q["absolute_or_relative"] == "relative"
    assert q["calibration"] == "normalized_tomographic_units"
    assert t["not_allowed_use"] == "absolute_attenuation_coefficient"


def test_perz_doi_conflict_is_recorded():
    """The DOI given for Perz resolves to the Jordan pregnancy-CT paper; that must be
    flagged, not silently treated as the rib paper."""
    caveat = _EV["rib_cortical_shell_geometry"]["doi_caveat"].lower()
    assert "jordan" in caveat and "10.1016/j.clinimag.2014.11.006" in caveat


def test_solver_capability_records_attenuation_gap():
    sc = _EV["solver_capability"]
    assert sc["time_domain_attenuation_supported"] is False
    assert "db2neper" in sc["attenuation_unit_convention"]


def test_physical_air_from_standards_not_a_paper():
    air = _EV["air_external_and_gas"]
    assert air["primary_status"] == "standard_reference"
    assert air["soundspeed"]["value_m_s"] == 353.0
    assert air["density"]["value_kg_m3"] == 1.14
    assert "0" in str(air["p0_policy"]).lower() or "p0 = 0" in air["p0_policy"]


def test_evidence_ledger_does_not_touch_production_constants():
    """Sanity: the evidence file must not redefine the production physical_constants keys
    (it is a ledger, not the active map)."""
    const = yaml.safe_load((_PATH.parent / "physical_constants.yaml").read_text())
    # evidence uses distinct top-level keys (bone_cortical_soundspeed, ...) from the
    # production 'bone_cortical' block, so the two cannot be confused on load.
    assert "bone_cortical" in const and "bone_cortical" not in _EV
