"""Halo's environment eval script with the fraudrl environments registered.

    PYTHONPATH=<fraudrl>/integrations/halo:$PYTHONPATH python <fraudrl>/integrations/halo/eval_fraudrl.py \\
        --env_type fraudrl_statement_agent --dataset data/halo/agent --split test \\
        --base_url http://localhost:8000/v1 --model <served-model> --num_examples 20
"""

import fraudrl_halo

fraudrl_halo.register()

from scripts.environments.inference.eval_env import main  # noqa: E402

if __name__ == "__main__":
    main()
