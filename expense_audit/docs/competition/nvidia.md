# NVIDIA
This page is still under contruction

|  |  |
| **Amount** | $100 per participant |
| **What you get** | Cloud GPU compute credits on NVIDIA Brev |
| **Good for** | Model fine-tuning, post-training, inference, reinforcement learning, and GPU-accelerated experiments |
| **Related tracks** | [[Optimization]], [[Post-training]]  |
| **Support** | [brev-support@nvidia.com](mailto:brev-support@nvidia.com) |

> **Redeem your credits before launching an instance.** GPU instances consume credits while running, even if you're not actively using them. Stop or delete your instances when you're done.
## 1. Create an account

Sign up at [brev.nvidia.com](https://brev.nvidia.com/).

An organization should be created for you automatically. If not, create one from the organization selector. Make sure you're in the correct organization before redeeming your credits.

## 2. Redeem your code

This is still under construction till Thursday

## 3. Launch a GPU instance

1. In the [Brev Console](https://brev.nvidia.com/), go to **GPUs → New Instance**.
1. Give your instance a name.
1. Select your GPU type, cloud provider, and available configuration.
1. Configure your development environment and storage.
1. Review the hourly cost and launch the instance.
Choose your GPU based on your workload:

| GPU | Good for |
| NVIDIA H100 / H200 | Compute-intensive training and post-training |
| NVIDIA B200 | Large-scale, high-performance AI workloads |

GPU availability and hourly pricing vary by cloud provider.

## 4. Install the Brev CLI

The Brev CLI lets you connect to your GPU instances directly from your terminal and automatically manages SSH configuration.

**macOS:**

```
brew install brevdev/homebrew-brev/brev
```

**Linux / Windows (WSL):**

```
bash -c "$(curl -fsSL https://raw.githubusercontent.com/brevdev/brev-cli/main/bin/install-latest.sh)"
```

Authenticate and sync your instances:

```
brev login
brev refresh
brev list
```

The login command opens your browser to authenticate with your Brev account.

## 5. Connect to your GPU

Once your instance is running, connect using its name:

```
brev shell my-instance
```

Alternatively, use SSH:

```
ssh my-instance
```

Check that your GPU is available:

```
nvidia-smi
```

Brev's standard development environments come with NVIDIA drivers, CUDA, Python, and Docker already configured.

You can now clone your repository, install your dependencies, and start running GPU workloads.

To check GPU availability from PyTorch (if installed):

```
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## 6. Set up your development environment (optional)

You can work directly on your remote GPU instance using VS Code or Jupyter.

**VS Code / Cursor:**

1. Install the **Remote - SSH** extension.
1. Run `brev refresh` on your local machine.
1. Open the command palette and select **Remote-SSH: Connect to Host**.
1. Select your Brev instance.
**Jupyter:**

Follow the connection instructions in the Brev Console or use SSH port forwarding to access a Jupyter server running on your instance.

You can also use [Brev Launchables](https://docs.nvidia.com/brev/concepts/launchables) to deploy preconfigured environments with specific GPUs, dependencies, containers, and repositories.

## 7. Stop or delete your instance

When you're not using your GPU, stop your instance (if supported):

```
brev stop my-instance
```

Restart it when you need it again:

```
brev start my-instance
```

When you're completely done, delete it:

```
brev delete my-instance
```

Stopping an instance releases the GPU but may still incur storage costs. Deleting an instance permanently removes its data.

**Back up your model weights, checkpoints, datasets, and code before deleting an instance.**

## Gotchas

- **An idle GPU still costs money.** Closing your terminal or disconnecting from SSH does not stop your instance.
- **A zero credit balance can result in instance deletion.** Brev may pause supported instances and delete others. Remaining resources may also be deleted if credits are not replenished.
- **Stopped instances may still incur storage charges.**
- **Not all instances support stopping and restarting.** Check the provider's capabilities before launching.
- **GPU availability is not guaranteed.** Restarting a stopped instance may fail if the provider
