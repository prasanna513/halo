"""Launch Halo's async GRPO with environments with the fraudrl environments registered.

Run from the Halo checkout, in place of scripts/training/grpo/environmental.py:

    PYTHONPATH=<fraudrl>/integrations/halo:$PYTHONPATH \\
        torchrun --nproc_per_node=<N> <fraudrl>/integrations/halo/train_fraudrl.py <config.yaml>
"""

import fraudrl_halo

fraudrl_halo.register()

from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from scripts.training.grpo.environmental import main  # noqa: E402

if __name__ == "__main__":
    with_distributed_teardown(main)()
