import optuna

from regression_passenger.modeling.tune import StopWhenStalled


def run_study(values: list[float], patience: int, min_gain: float) -> tuple[int, bool]:
    """Feed a fixed sequence of objective values; return trials run and whether it stalled."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    stopper = StopWhenStalled(patience, min_gain)
    study.optimize(lambda trial: values[trial.number], n_trials=len(values), callbacks=[stopper])
    return len(study.trials), stopper.stopped


def test_gains_below_min_gain_do_not_reset_patience():
    # Each trial improves by 0.01, below the 0.03 noise level: it stalls after 3 trials.
    trials, stopped = run_study([17.36, 17.35, 17.34, 17.33, 17.32], patience=3, min_gain=0.03)
    assert (trials, stopped) == (4, True)


def test_real_gain_resets_patience():
    trials, stopped = run_study([17.36, 17.40, 17.30, 17.40, 17.40], patience=2, min_gain=0.03)
    assert (trials, stopped) == (5, True)


def test_runs_all_trials_while_improving():
    trials, stopped = run_study([17.36, 17.30, 17.20, 17.10], patience=2, min_gain=0.03)
    assert (trials, stopped) == (4, False)
