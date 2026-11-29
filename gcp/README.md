# Run the seed-17 comparison on Google Cloud

The reduced run covers native GEARS and DepMap with attention on all five pair splits. Each fit trains for five epochs at seed 17. Start with the existing Colab run directory so the launcher can reuse completed fits and resume a compatible checkpoint.

## Set up the VM

1. Check that the Google Cloud project has active billing, the promotional credit covers Compute Engine, and the project has one regional NVIDIA L4 and one global GPU available. In an L4 zone, create an on-demand `g2-standard-4` VM named `ml4fg-seed17` with Ubuntu 24.04 LTS and a 60 GB persistent boot disk. Use the **Stop** action and a **10-hour maximum run time** under Availability policies. This leaves the disk attached when compute stops. [GPU quota and prerequisites](https://docs.cloud.google.com/compute/docs/gpus/create-vm-with-gpus) · [Set the time limit](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime)
2. Open SSH to the VM. Install the supported NVIDIA driver, then confirm `nvidia-smi` lists the L4. Google's installer can require a reconnect and a second invocation after reboot. [Install the NVIDIA driver](https://docs.cloud.google.com/compute/docs/gpus/install-drivers-gpu)
3. On the VM, install the runner and CUDA-enabled PyTorch. Prefer the PyTorch build recorded in the existing fit's `run.json` if that build is available. Record the installed versions because changing GPU or software can change floating-point results after resuming. [PyTorch CUDA wheels](https://pytorch.org/get-started/previous-versions/)

```bash
sudo apt-get update
sudo apt-get install -y git python3-venv
git clone --branch codex/colab-final-run --single-branch \
  https://github.com/micepram/ml4fg-gene-pair-prediction.git "$HOME/ml4fg"
cd "$HOME/ml4fg"
python3 -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -m pip install -r gpu/requirements-colab.txt
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())'
```

## Transfer the existing run

In Colab, stop the training cell and allow it to checkpoint and settle its session ledger. Once it has stopped, download `MyDrive/ML4FG_GPU/final_full_cell_20h` from Drive and extract it locally. Copy the entire folder, including `protocol.json`, `inputs/`, the fit directories and `session_budget.json`. The same folder contains the previously reused interim fits.

With the Google Cloud CLI authenticated on your Mac, set `ML4FG_PROJECT` and `ML4FG_ZONE` to your project ID and the VM zone. From the directory containing the extracted folder, run:

```bash
gcloud compute scp --project="$ML4FG_PROJECT" --zone="$ML4FG_ZONE" --recurse \
  final_full_cell_20h ml4fg-seed17:~/
```

The launcher verifies the pinned training code and input hashes. It skips completed fits and restores the last checkpoint of an interrupted fit. If Colab lost its runtime before recording a clean stop, the existing reservation counts against the shared budget and must expire before another session can reserve time.

## Start the detached job

In the VM SSH shell:

```bash
sudo systemd-run --unit=ml4fg-seed17 --collect \
  --uid="$(id -u)" --gid="$(id -g)" --working-directory="$HOME/ml4fg" \
  "$HOME/ml4fg/.venv/bin/python" -u -m gpu.run_final \
  --output "$HOME/final_full_cell_20h" --seed17-only --session-hours 9
```

Training keeps running after SSH closes. View the log with `sudo journalctl -u ml4fg-seed17 -f`. The runner completes at most ten fits in the reduced scope and writes `final_coverage.json` and `final_summary.csv` into the transferred run directory. The VM time limit is measured from VM startup, including driver installation and file transfer. For a run that could use all nine training hours, make sure at least nine hours remain on the VM timer when starting. The persistent boot disk preserves the run after the VM stops. Start the VM again if needed to retrieve files from that disk.
