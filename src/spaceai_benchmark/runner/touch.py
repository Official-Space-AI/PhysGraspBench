"""Touch signal of the policy interface: what a touch-track policy reads.

`touch.jaw_force_n[2]` reduces each jaw's force over one policy interval (the protocol's median; the mean only for
comparisons),
plus Gaussian noise (sigma 0.05 N), quantized to 0.08 N, and delivered one policy step late, with no other filter.
The scorer reads the true force; this signal is only what the policy sees.
Negative readings are kept, as a zeroed force sensor with noise would give them.
"""

import numpy as np

from .. import protocol

SIGMA_N = protocol.TOUCH_NOISE_SIGMA_N
QUANTUM_N = protocol.TOUCH_QUANTUM_N
DELAY_STEPS = protocol.TOUCH_DELAY_POLICY_STEPS


class TouchSensor:
    """Per-jaw touch signal built from the true per-substep jaw force of each finished policy interval."""

    def __init__(self, sigma_n=SIGMA_N, quantum_n=QUANTUM_N, delay_steps=DELAY_STEPS, seed=0,
                 statistic=protocol.TOUCH_STATISTIC):
        self.sigma_n = float(sigma_n)
        self.quantum_n = float(quantum_n)
        self.delay_steps = int(delay_steps)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        if statistic not in ("mean", "median"):
            raise ValueError(f"unknown touch statistic {statistic!r}")
        self.statistic = statistic
        self.windows = []

    def record(self):
        record = {"sigma_n": self.sigma_n, "quantum_n": self.quantum_n, "delay_steps": self.delay_steps,
                  "seed": self.seed, "window": "one policy interval"}
        # The mean leaves the key out of the signature.
        if self.statistic != "mean":
            record["statistic"] = self.statistic
        return record

    def windows_needed(self, step):
        """How many finished intervals the observation at policy step `step` reads."""
        return max(0, step - self.delay_steps)

    def push(self, window_force):
        """Add one finished interval: the true per-jaw force of its substeps, [n_substeps, 2]."""
        forces = np.asarray(window_force, dtype=np.float64)
        reduce = np.median if self.statistic == "median" else np.mean
        self.windows.append(reduce(forces, axis=0))

    def observe(self, step):
        """Signal at the start of policy step `step`.

        The freshest finished interval is `step - 1`; a delay of one step gives the interval before it.
        Before any interval has finished, the true value is zero and only the noise is seen.
        """
        i = step - 1 - self.delay_steps
        true = self.windows[i] if i >= 0 else np.zeros(2)
        noisy = true + self.rng.normal(0.0, self.sigma_n, size=2)
        # Adding 0.0 turns -0.0 into 0.0.
        return np.round(noisy / self.quantum_n) * self.quantum_n + 0.0
