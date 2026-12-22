#!/bin/bash
# One-time setup on Talapas (run on a login node or in an interactive job).
# Creates a personal conda environment with versions that cnetwork.py was written against
# (NumPy 2.x / recent SciPy changed scalar-conversion and np.matrix behaviour used in cnetwork).
set -euo pipefail
ENV_NAME=${ENV_NAME:-magma}

module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "conda env '$ENV_NAME' already exists"
else
  conda create -y -n "$ENV_NAME" -c conda-forge \
    "python=3.11" "numpy=1.26" "scipy=1.11" "matplotlib>=3.7" "networkx>=3.1"
fi
conda activate "$ENV_NAME"
python -c "import numpy, scipy, matplotlib, networkx; print('numpy', numpy.__version__, '| scipy', scipy.__version__, '| matplotlib', matplotlib.__version__, '| networkx', networkx.__version__)"
