# ROCm WSL Training Setup

Native Windows ROCm can detect the AMD GPU, but AMD's ROCm 7.2.1 Windows
limitations state that ML training is not supported. Use WSL/Linux for GPU
training.

## 1. Enable WSL from Administrator PowerShell

Run PowerShell as Administrator:

```powershell
dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart
dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart
wsl --set-default-version 2
wsl --install -d Ubuntu-24.04
```

Restart Windows if prompted.

## 2. Open Ubuntu 24.04 and enter the repo

```bash
cd "/mnt/c/Users/jerem/Downloads/jeremy_referee_system_claude 2/jeremy_referee_system_claude 2"
```

## 3. Install project and ROCm PyTorch packages

```bash
sudo apt update
sudo apt install -y python3.12 python3.12-venv python3-pip wget
python3.12 -m venv .venv-wsl-rocm
source .venv-wsl-rocm/bin/activate
python -m pip install --upgrade pip wheel
python -m pip install numpy==1.26.4 timm scikit-learn matplotlib seaborn pyyaml tqdm Pillow opencv-python

wget https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/torch-2.9.1%2Brocm7.2.0.lw.git7e1940d4-cp312-cp312-linux_x86_64.whl
wget https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/torchvision-0.24.0%2Brocm7.2.0.gitb919bd0c-cp312-cp312-linux_x86_64.whl
wget https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/triton-3.5.1%2Brocm7.2.0.gita272dfa8-cp312-cp312-linux_x86_64.whl
wget https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/torchaudio-2.9.0%2Brocm7.2.0.gite3c6ee2b-cp312-cp312-linux_x86_64.whl

python -m pip uninstall -y torch torchvision triton torchaudio
python -m pip install \
  torch-2.9.1+rocm7.2.0.lw.git7e1940d4-cp312-cp312-linux_x86_64.whl \
  torchvision-0.24.0+rocm7.2.0.gitb919bd0c-cp312-cp312-linux_x86_64.whl \
  torchaudio-2.9.0+rocm7.2.0.gite3c6ee2b-cp312-cp312-linux_x86_64.whl \
  triton-3.5.1+rocm7.2.0.gita272dfa8-cp312-cp312-linux_x86_64.whl

location=$(python -m pip show torch | grep Location | awk -F ": " '{print $2}')
cd "${location}/torch/lib/"
rm -f libhsa-runtime64.so*
cd "/mnt/c/Users/jerem/Downloads/jeremy_referee_system_claude 2/jeremy_referee_system_claude 2"
```

## 4. Verify GPU visibility

```bash
source .venv-wsl-rocm/bin/activate
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
print("device_count:", torch.cuda.device_count())
print("device_name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("hip_version:", getattr(torch.version, "hip", None))
PY
```

## 5. Run 3 epochs

```bash
source .venv-wsl-rocm/bin/activate
python train.py --dataset "training data" --config configs/rocm_3epoch.yaml --device cuda
```
