#!/bin/bash
#SBATCH --account=p201525
#SBATCH --job-name=pe-setup
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH --partition=zen4_0768
#SBATCH --qos=zen4_0768
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# The ASC environment, built with LUMI's package versions (2026-12-03).
#
# Every reference result was measured on LUMI, in its PyTorch container (Python 3.12.9, torch 2.6.0, transformers
# 4.51.1, datasets 3.5.0). The September venv on fs201378 had drifted to torch 2.13 / transformers 5.15 / datasets
# 5.0, a major transformers release with changed defaults, so an ASC-versus-LUMI comparison would have mixed the
# hardware with the libraries. This builds a separate venv instead and leaves the old one untouched:
#   - uv provides Python 3.12.9 itself (numpy 1.26.4, LUMI's, has no wheels for 3.13, the module ASC loads);
#   - every package is installed under internal/asc/lumi-constraints.txt, LUMI's `pip list` with the ROCm-only
#     builds left out, so whatever is installed gets LUMI's version; torch==2.6.0 from PyPI is the CUDA 12.4 build;
#   - the OLMo fork is cloned into the GPU project at LUMI's commit (the retain stream of the relearning attack);
#   - the last step compares every installed package with the constraints and fails on any difference.
#
# uv is fast and the login node has internet, so run it there:
#   bash internal/asc/setup_env.sh
# (or `sbatch internal/asc/setup_env.sh`; the directives above are the CPU partition.)
#
# Optional env vars:
#   PE_REPO / PE_VENV / PE_DATA / PE_SCRATCH   see internal/asc/env.sh
#   PE_PY_VERSION      Python for the venv                 (default: 3.12.9, LUMI's)
#   PE_CONSTRAINTS     version pins                        (default: internal/asc/lumi-constraints.txt)
#   INSTALL_OLMO       1 to clone and install the OLMo fork (default: 1)
#   OLMO_DIR           where the fork goes                 (default: /scratch/fs201525/sr44833/code/OLMo)
#   OLMO_COMMIT        the fork's commit                   (default: 5ec5f979..., LUMI's)
#   RECREATE_VENV      1 to delete and rebuild the venv    (default: 0)
#   RUN_MEASURE        1 to run measure_forget_set         (default: 0)

set -u
set -o pipefail

PE_DATA="${PE_DATA:-/data/fs201378/sr44833}"
PE_SCRATCH="${PE_SCRATCH:-/scratch/fs201378/sr44833}"
PE_REPO="${PE_REPO:-/scratch/fs201525/sr44833/code/pretrain-experiments}"
PE_VENV="${PE_VENV:-/scratch/fs201525/sr44833/venvs/pe-lumi}"
PE_PY_VERSION="${PE_PY_VERSION:-3.12.9}"
PE_CONSTRAINTS="${PE_CONSTRAINTS:-${PE_REPO}/internal/asc/lumi-constraints.txt}"
UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"

INSTALL_OLMO="${INSTALL_OLMO:-1}"
OLMO_DIR="${OLMO_DIR:-/scratch/fs201525/sr44833/code/OLMo}"
OLMO_COMMIT="${OLMO_COMMIT:-5ec5f979623814def7f48b0ee76c38a6ae8f2c93}"
RUN_MEASURE="${RUN_MEASURE:-0}"
RECREATE_VENV="${RECREATE_VENV:-0}"

step () { echo ""; echo "=============================================="; echo "  $*"; echo "=============================================="; }
die  () { echo "ERROR: $*" >&2; exit 1; }

step "0. Context"
echo "  host:        $(hostname)"
echo "  repo:        $PE_REPO"
echo "  venv:        $PE_VENV"
echo "  python:      $PE_PY_VERSION (uv: $UV)"
echo "  constraints: $PE_CONSTRAINTS"
[ -d "$PE_REPO" ] || die "no repository at $PE_REPO -- unpack it there or set PE_REPO"
[ -f "$PE_CONSTRAINTS" ] || die "no constraints file at $PE_CONSTRAINTS"
[ -x "$UV" ] || die "uv not found (install: curl -LsSf https://astral.sh/uv/install.sh | sh)"

# Build artefacts on the GPU project's scratch, not $HOME (50 GB). Cache and venv share a filesystem, so uv
# hardlinks instead of copying, and a purged cache leaves the venv intact.
export UV_CACHE_DIR="${UV_CACHE_DIR:-/scratch/fs201525/sr44833/.cache/uv}"
export TMPDIR="${TMPDIR:-/scratch/fs201525/sr44833/tmp}"
mkdir -p "$UV_CACHE_DIR" "$TMPDIR" "$(dirname "$PE_VENV")"

step "1. Python $PE_PY_VERSION"
module purge 2>/dev/null || true
"$UV" python install "$PE_PY_VERSION" || die "uv could not install Python $PE_PY_VERSION"

step "2. Virtualenv"
if [ "$RECREATE_VENV" = "1" ] && [ -d "$PE_VENV" ]; then
  echo "  RECREATE_VENV=1 -> removing $PE_VENV"
  rm -rf "$PE_VENV"
fi
if [ -f "${PE_VENV}/bin/activate" ]; then
  echo "  reusing existing venv"
else
  "$UV" venv --python "$PE_PY_VERSION" --seed "$PE_VENV" || die "venv creation failed"
fi
PY="${PE_VENV}/bin/python"
"$PY" --version

step "3. pretrain-experiments and everything the suite imports"
# pyproject.toml declares only part of what the evaluations import; LUMI's container simply had the rest
# (datasets, scipy, scikit-learn, pyarrow, h5py, safetensors, optuna for the driver, accelerate).
"$UV" pip install --python "$PY" -c "$PE_CONSTRAINTS" \
  -e "${PE_REPO}[eval]" datasets scipy scikit-learn pyarrow h5py safetensors requests optuna accelerate \
  || die "install failed"

step "4. OLMo fork at LUMI's commit"
if [ "$INSTALL_OLMO" != "1" ]; then
  echo "  INSTALL_OLMO=0 -> skipped (the relearning attack on unrelated text needs it)"
else
  if [ ! -d "$OLMO_DIR/.git" ]; then
    git clone https://github.com/sbordt/OLMo "$OLMO_DIR" || die "git clone failed"
  fi
  git -C "$OLMO_DIR" cat-file -e "${OLMO_COMMIT}^{commit}" 2>/dev/null || git -C "$OLMO_DIR" fetch origin \
    || die "git fetch failed"
  git -C "$OLMO_DIR" checkout --detach "$OLMO_COMMIT" || die "could not check out $OLMO_COMMIT"
  "$UV" pip install --python "$PY" -c "$PE_CONSTRAINTS" -e "${OLMO_DIR}[all]" || die "OLMo install failed"
  CFG="$OLMO_DIR/configs/official-0425/OLMo2-1B-stage1.yaml"
  echo "  retain-stream config: $(md5sum "$CFG" 2>/dev/null || echo "MISSING $CFG")"
  echo "  (LUMI's: 48489f7c61b814a1e6799f8a1514d9a0)"
fi

step "5. Verify: versions against the constraints, imports, CUDA"
"$PY" - "$PE_CONSTRAINTS" <<'PYEOF' || die "verification failed"
import importlib, importlib.metadata as md, re, sys
pins = {}
for line in open(sys.argv[1], encoding="utf-8"):
    line = line.split("#", 1)[0].strip()
    if "==" in line:
        name, ver = line.split("==", 1)
        pins[re.sub(r"[-_.]+", "-", name).lower()] = ver
installed = {re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower(): d.version for d in md.distributions()}
for tool in ("pip", "setuptools", "wheel"):     # uv's seed packages: installers, never imported by the suite
    installed.pop(tool, None)
bad = {n: (v, pins[n]) for n, v in installed.items() if n in pins and v.split("+")[0] != pins[n]}
print(f"  {sum(n in pins for n in installed)} installed packages are pinned; {len(bad)} differ from LUMI")
for n, (v, p) in sorted(bad.items()):
    print(f"    DIFFERS {n}: {v} (LUMI {p})")
for m in ["torch", "transformers", "datasets", "tokenizers", "numpy", "accelerate", "huggingface_hub", "olmo"]:
    try:
        mod = importlib.import_module(m)
        print(f"  {m:18s} {getattr(mod, '__version__', 'present')}")
    except ImportError as e:
        print(f"  {m:18s} MISSING ({e})")
import torch
print(f"  torch CUDA build {torch.version.cuda}; GPU visible here: {torch.cuda.is_available()} (False on a login node)")
sys.exit(1 if bad else 0)
PYEOF

step "6. Validate the runtime path"
# The exact file every job sources, with this venv
export PE_VENV
# shellcheck disable=SC1091
source "${PE_REPO}/internal/asc/env.sh" || die "internal/asc/env.sh failed"
echo "  env.sh sourced cleanly; python is $(command -v python)"

if [ "$RUN_MEASURE" = "1" ]; then
  step "7. Measure |D_f|"
  python internal/uwiki/measure_forget_set.py --output-json "${PE_DATA}/forget_set_measurement.json" \
    || die "measure_forget_set.py failed"
fi

step "Done"
echo "  venv: $PE_VENV (the default of internal/asc/env.sh)"
