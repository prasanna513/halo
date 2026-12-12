"""Run a stock Halo script with the tender_gym environment registered (Halo's wrapper pattern: Ray actors pickle the
factory as an import of tender_gym.halo_env, so every node imports it).

    python -m tender_gym.halo_run eval  <eval_env.py flags>       # scripts/environments/inference/eval_env.py
    python -m tender_gym.halo_run train <config.yaml> [flags]     # scripts/training/grpo/environmental.py (under torchrun)

HALO_ROOT points at the Halo checkout (default: the current directory)."""
import os
import runpy
import sys

import tender_gym.halo_env  # noqa: F401  registers "tender_gym"

SCRIPTS = {"eval": "scripts/environments/inference/eval_env.py", "train": "scripts/training/grpo/environmental.py"}


def install_deadline():
    """TENDER_TRAIN_DEADLINE (unix seconds): at the first step end past it, save a checkpoint and stop the run cleanly,
    so a timed rental never ends mid weight-update. Added to every transformers Trainer built in this process."""
    deadline = float(os.environ.get("TENDER_TRAIN_DEADLINE") or 0)
    if not deadline:
        return
    import time

    from transformers import Trainer, TrainerCallback

    class Deadline(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if time.time() >= deadline:
                print(f"[tender] deadline reached at step {state.global_step}: saving and stopping", flush=True)
                control.should_save = True
                control.should_training_stop = True
            return control

    init = Trainer.__init__

    def patched(self, *a, **k):
        init(self, *a, **k)
        self.add_callback(Deadline())

    Trainer.__init__ = patched


def main():
    which, rest = sys.argv[1], sys.argv[2:]
    if which == "train":
        install_deadline()
    root = os.environ.get("HALO_ROOT", os.getcwd())
    if root not in sys.path:
        sys.path.insert(0, root)
    path = os.path.join(root, SCRIPTS[which])
    sys.argv = [path, *rest]
    runpy.run_path(path, run_name="__main__")


if __name__ == "__main__":
    main()
