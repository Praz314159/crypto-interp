"""Measures: named, versioned, cached quantities computed from checkpoints.

::

    from crypto_interp import measures, runs

    pop = runs.query(experiment="003", d_mlp=20, weight_decay=2.0)
    df = measures.kernel_noise.over(pop)                            # latest checkpoints
    traj = measures.kernel_noise.over(pop[0], checkpoints="all")    # one trajectory
    result = measures.kernel_noise.at(pop[0].latest())              # with array fields

See :mod:`crypto_interp.measures.core` for the framework.
"""

from .bridge import VoronoiBridge, voronoi_bridge
from .characters import (
    CharAblation,
    EnergySupport,
    Fourier2D,
    Helpers,
    NeuronClusters,
    char_ablation,
    energy_support,
    fourier2d,
    helpers,
    neuron_clusters,
)
from .clock import (
    ClockDefect,
    ClockRepair,
    ClockResiduals,
    clock_defect,
    clock_repair,
    clock_residuals,
    token_table,
)
from .core import REGISTRY, Measure, RunMeasure, measure, run_measure
from .dynamics import (
    DynamicsMarkers,
    GrokStatus,
    LossSpikes,
    dynamics_markers,
    grok_status,
    loss_spikes,
)
from .errors import ErrorProfile, errors
from .kernel import REGIMES, KernelNoise, kernel_noise
from .lwe import LWERecovery, lwe_recovery
from .noise import NOISE_CLASSES, NoiseModes, noise_modes
from .varmod import VarModAccuracy, varmod_accuracy
from .vernier import VernierHelix, vernier_helix

__all__ = [
    "run_measure",
    "grok_status",
    "dynamics_markers",
    "loss_spikes",
    "LossSpikes",
    "RunMeasure",
    "GrokStatus",
    "DynamicsMarkers",
    "neuron_clusters",
    "helpers",
    "fourier2d",
    "energy_support",
    "char_ablation",
    "NeuronClusters",
    "Helpers",
    "Fourier2D",
    "EnergySupport",
    "CharAblation",
    "NOISE_CLASSES",
    "REGIMES",
    "REGISTRY",
    "ClockDefect",
    "ClockRepair",
    "ClockResiduals",
    "ErrorProfile",
    "KernelNoise",
    "LWERecovery",
    "Measure",
    "NoiseModes",
    "VarModAccuracy",
    "VernierHelix",
    "VoronoiBridge",
    "clock_defect",
    "clock_repair",
    "clock_residuals",
    "errors",
    "kernel_noise",
    "lwe_recovery",
    "measure",
    "noise_modes",
    "token_table",
    "varmod_accuracy",
    "vernier_helix",
    "voronoi_bridge",
]
