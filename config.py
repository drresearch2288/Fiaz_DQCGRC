"""All settings of the improved experiment. Change them BEFORE the first run, not between runs."""

COMMON = dict(
    # ---- data: exactly as in the first experiment, so its downloaded records are used again ----
    classes=["Normal", "AF", "PVC", "BBB"],
    tasks=["PTB-XL", "Chapman-Shaoxing", "CinC2021-rest"],
    fs_cnn=100, seconds=10, max_beats=16, beat_len=360,
    split=(0.70, 0.15, 0.15), split_seed=2026,
    shard_size=250, download_threads=32, physionet_threads=8,
    max_records_per_task=None, chapman_dirs=None, ningbo_dirs=None, challenge_groups=None,
    challenge_sources=["cpsc_2018", "cpsc_2018_extra", "georgia"],
    # ---- training recipe, the same for EVERY model ----
    batch=64, lr=1e-3, weight_decay=1e-2, dropout=0.3, class_weight_power=0.5,
    # ---- beat graph and reservoir ----
    beats=30, k_list=(2, 4, 8), embed_dim=128,
    n_res=256, rho=0.9, density=0.1, in_scale=1.5, leaks=(0.2, 0.4, 0.7, 1.0),
    # ---- continual learning ----
    memory=500, distill=0.5, later_lr=5e-4, ewc_lambda=1000.0, ewc_samples=1000,
    # ---- feature selection ----
    n_select=32, block_qubits=16, qaoa_p=3, alpha1=1.0, alpha2=0.5,
    shots=128, cobyla_maxiter=300, cold_restarts=5, mi_samples=4000,
    ridge=0.01, logistic_c=0.01, rf_trees=200,
)

MODES = {
    # Small check that everything works. NOT for the paper.
    "trial": dict(seeds=[0], epochs=2, later_epochs=1, use_per_task=600, evaluate_on="validation"),
    # The run whose numbers go into the paper.
    "full": dict(seeds=[0, 1, 2, 3, 4], epochs=10, later_epochs=5, use_per_task=None, evaluate_on="test"),
}


def get_config(mode):
    return dict(COMMON, mode=mode, **MODES[mode])
