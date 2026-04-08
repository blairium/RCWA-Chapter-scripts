import sys
import os
sys.path.insert(0, os.path.abspath('src'))
import numpy as np
from src.Roughness import generate_correlated_noise

def test_noise():
    noise = generate_correlated_noise(1000, 1.0, 100.0, 0.1)
    assert np.isclose(np.std(noise), 1.0)
    print("Test passed!")

if __name__ == "__main__":
    test_noise()
