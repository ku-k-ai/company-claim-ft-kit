# Windows 11 setup helper. Run from PowerShell inside this folder.
# You may use either Conda or your existing Python environment.

$ErrorActionPreference = "Stop"

Write-Host "Creating conda env patent-claim-ft with Python 3.11..."
conda create -y -n patent-claim-ft python=3.11
conda activate patent-claim-ft

Write-Host "Installing PyTorch CUDA 12.4 wheels..."
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

Write-Host "Installing project requirements..."
pip install -r requirements.txt

Write-Host "Done. Next: conda activate patent-claim-ft; python scripts/00_check_env.py"
