import sys
import os
sys.path.insert(0, os.path.abspath('src'))
from RCWA import calculate_first_order_transmission

def test_no_state_leakage():
    # Setup baseline with 0 roughness
    base_val = calculate_first_order_transmission(height=50, mat="Ni", period=100, sidewall_roughness=0)

    # Run with roughness which will mutate the cached array if not copied
    rough_val = calculate_first_order_transmission(height=50, mat="Ni", period=100, sidewall_roughness=5)

    # Run baseline again. Should exactly match the original base_val
    second_base_val = calculate_first_order_transmission(height=50, mat="Ni", period=100, sidewall_roughness=0)

    assert base_val == second_base_val, f"State leakage detected: {base_val} != {second_base_val}"
    assert rough_val != base_val, f"Roughness had no effect: {rough_val} == {base_val}"

    print("Tests passed!")

if __name__ == "__main__":
    test_no_state_leakage()
