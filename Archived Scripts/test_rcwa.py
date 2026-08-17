import numpy as np
from src.RCWA import calculate_first_order_transmission
from src.Roughness import apply_roughness


def test_isolated_island_removal():
    """
    Tests that the apply_roughness isolated island cleanup correctly removes
    small disconnected material regions and sets them back to vacuum.
    """
    # Create an artificial grid with a main material block and two isolated islands
    # Shape matching a typical small resolution
    epgrid = np.ones((50, 50), dtype=complex) * 1.0  # Vacuum
    epgrid[10:40, :] = 4.0  # Main material

    # Add isolated islands
    epgrid[5, 5] = 4.0
    epgrid[45, 45] = 4.0

    # Apply roughness function, forcing the condition (surface > 0 and sidewall > 0)
    # The actual applied roughness might shift the main block, but shouldn't create
    # more islands or fail the island check. We will set roughness very small
    # to avoid significant disruption to the block while triggering the logic.
    modified_grid = apply_roughness(
        epgrid.copy(),
        sidewall_roughness=0.1,
        surface_roughness=0.1,
        period=100.0,
        height=50.0,
    )

    # Check that isolated islands are gone (reverted to 1.0)
    # Because of displacement shifts, checking exact coordinates (5,5) might be tricky if they shifted,
    # but the logic specifically removes components that are NOT the main block.
    from skimage import measure

    imglabeled, island_count = measure.label(
        modified_grid.real, background=1, return_num=True, connectivity=2
    )

    # We expect exactly 1 island (the main block)
    assert island_count <= 1, (
        f"Expected 1 connected material region, found {island_count}."
    )


def test_no_state_leakage():
    # Setup baseline with 0 roughness
    base_val = calculate_first_order_transmission(
        height=50, mat="Ni", period=100, sidewall_roughness=0
    )

    # Run with roughness which will mutate the cached array if not copied
    rough_val = calculate_first_order_transmission(
        height=50, mat="Ni", period=100, sidewall_roughness=5
    )

    # Run baseline again. Should exactly match the original base_val
    second_base_val = calculate_first_order_transmission(
        height=50, mat="Ni", period=100, sidewall_roughness=0
    )

    assert base_val == second_base_val, (
        f"State leakage detected: {base_val} != {second_base_val}"
    )
    assert rough_val != base_val, f"Roughness had no effect: {rough_val} == {base_val}"

    print("Tests passed!")


if __name__ == "__main__":
    test_no_state_leakage()
