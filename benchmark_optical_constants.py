import time
import functools
from src.data import get_optical_constants

def benchmark():
    # Warm up
    get_optical_constants("Ni", 6.7)

    start_time = time.time()
    iterations = 1000
    for _ in range(iterations):
        get_optical_constants("Ni", 6.7)
    end_time = time.time()

    print(f"Time for {iterations} iterations: {end_time - start_time:.4f} seconds")
    print(f"Average time per iteration: {(end_time - start_time) / iterations:.6f} seconds")

if __name__ == "__main__":
    benchmark()
