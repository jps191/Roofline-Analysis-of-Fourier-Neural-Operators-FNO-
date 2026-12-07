"""fnoperf: cross-architecture performance characterization of FNO spectral layers.

Everything here is written to run unchanged on Windows (WDDM) and Linux
clusters, on any CUDA GPU. Hardware-specific values are never hard-coded;
they are queried at runtime (see env.py) or loaded from results/roofline/.
"""

__version__ = "0.1.0"
