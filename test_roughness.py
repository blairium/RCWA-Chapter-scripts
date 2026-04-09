import numpy as np
from src.Roughness import generate_correlated_noise


def test_noise():
    noise = generate_correlated_noise(1000, 1.0, 100.0, 0.1)
    assert np.isclose(np.std(noise), 1.0)
    print("Test passed!")

def test_apply_roughness_determinism():
    from src.Roughness import GratingRoughnessApplier
    # Mock epgrid
    np.random.seed(42)
    Nx, Ny = 100, 100
    epgrid_base = np.empty((Nx, Ny), dtype=complex)
    epgrid_base[:] = 1.0**2
    epgrid_base[Nx // 4 : 3 * Nx // 4, :] = 2.0**2

    # Patch generate_correlated_noise to return deterministic array
    orig_noise = GratingRoughnessApplier.generate_correlated_noise

    def deterministic_noise(n_points, *args, **kwargs):
        # Return a simple deterministic wave
        return np.linspace(-2, 2, n_points)

    GratingRoughnessApplier.generate_correlated_noise = deterministic_noise

    try:
        res1 = GratingRoughnessApplier.apply_roughness(
            epgrid_base.copy(),
            sidewall_roughness=30,
            period=100.0,
            height=50.0,
            surface_roughness=30
        )

        # We also assert that res1 is correctly modified (it's not equal to base)
        assert not np.allclose(res1, epgrid_base), "apply_roughness did not modify the grid"

        # Verify it reproduces perfectly across identical calls
        res2 = GratingRoughnessApplier.apply_roughness(
            epgrid_base.copy(),
            sidewall_roughness=30,
            period=100.0,
            height=50.0,
            surface_roughness=30
        )
        assert np.allclose(res1, res2), "apply_roughness is not deterministic"
    finally:
        # Restore original function
        GratingRoughnessApplier.generate_correlated_noise = orig_noise


if __name__ == "__main__":
    test_noise()
    test_apply_roughness_determinism()
