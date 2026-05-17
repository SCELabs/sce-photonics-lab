from sce_photonics.policies.photonic_regime_policy import classify_photonic_regime


def test_policy_fragmentation_like_case() -> None:
    output = classify_photonic_regime(
        metrics={
            "fringe_visibility": 0.2,
            "fragmentation_risk": 0.9,
            "spectral_entropy": 0.8,
            "phase_gradient_disorder": 0.8,
            "phase_coherence": 0.01,
        },
        sce_result={"regime": "fragmentation", "behavior": "oscillatory_edge"},
    )
    assert output["photonic_regime"] == "fragmentation_like"


def test_policy_unity_like_case() -> None:
    output = classify_photonic_regime(
        metrics={
            "fringe_visibility": 0.99,
            "fragmentation_risk": 0.1,
            "spectral_entropy": 0.15,
            "phase_gradient_disorder": 0.2,
            "phase_coherence": 0.07,
            "geometry": "symmetric",
        },
        sce_result={"regime": "boundary", "behavior": "stable", "geometry": "symmetric"},
    )
    assert output["photonic_regime"] == "unity_like"


def test_policy_boundary_like_case() -> None:
    output = classify_photonic_regime(
        metrics={
            "fringe_visibility": 0.95,
            "fragmentation_risk": 0.4,
            "spectral_entropy": 0.45,
            "phase_gradient_disorder": 0.35,
            "phase_coherence": 0.03,
            "geometry": "mixed",
        },
        sce_result={"regime": "boundary", "behavior": "oscillatory_edge", "geometry": "mixed"},
    )
    assert output["photonic_regime"] == "boundary_like"
