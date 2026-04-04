## 2026-04-03 - [Array Step Precision in Gaussian Filtering]
**Learning:** When creating symmetrical filter kernels (like the Gaussian kernel for RCWA spatial roughness), generating coordinate arrays directly from float bounds (e.g. `np.arange(-correlation_length, correlation_length)`) causes an asymmetrical and unpredictable array size if the float is non-integer.
**Action:** Always explicitly round and cast filter bounds to integers (`np.ceil(length)`) to guarantee a perfectly symmetric array index layout, ensuring predictable mathematical convolution behavior and deterministic roughness application.

## 2026-04-04 - [State Leakage via functools.lru_cache on Mutable Arrays]
**Learning:** Decorating a function that returns a NumPy array with `@functools.lru_cache` creates a dangerous state-leakage vulnerability. Downstream functions that mutate the array in-place (e.g., applying roughness via boolean masking slicing) will permanently corrupt the cached object, causing mathematically incorrect outputs for all subsequent calls utilizing the same parameters.
**Action:** Always call `.copy()` immediately upon retrieving a mutable object (like a NumPy array or list) from an LRU-cached function before passing it to any downstream logic that might alter its state.
