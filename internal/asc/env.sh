# shellcheck shell=bash
#
# MUSICA (docs.asc.ac.at) site environment. Sourced by the job scripts in this
# directory before internal/uwiki/unlearn_cell_body.sh.
#
# Everything site-specific lives here: module stack, virtualenv, storage roots.
# Nothing about the experiments themselves -- the dispatch, the budget model and
# the eight methods are shared with every other site.
#
# ---------------------------------------------------------------------------
# Storage split:
#
#   $SCRATCH  code   -- the repo, the venv, the OLMo clone, pip cache, TMPDIR
#   $DATA     data   -- HuggingFace cache, sweep outputs, checkpoints
#
# Scratch is fast but "may be cleared when space is needed" (MUSICA docs), so
# only things that are cheap to rebuild live there: a purge costs you a git
# clone and one setup job. Anything expensive to regenerate -- downloaded
# weights, and above all the sweep checkpoints that cost GPU hours -- stays on
# $DATA, which is permanent. Do not move OUTPUT_ROOT to scratch.
#
# $HOME is deliberately unused: 50 GB, and the docs say it is not for research
# data.
# ---------------------------------------------------------------------------
#
# One-time setup is done by internal/asc/setup_env.sh -- submit that first.
#
# Two projects (2026-12-03). The GPU project is p201525 (storage fs201525): new code and every new output go there.
# The old project p201378 (fs201378) has no GPU hours, but it holds what is expensive to rebuild, read from there:
# the virtualenv, the 170 GB Hugging Face cache (with the login token), the OLMo clone and the forget cache. Both
# old roots are named explicitly: $DATA and $SCRATCH follow the login's default account, still p201378, and would
# move with it.
#
# Overridable env vars:
#   PE_PROJECT       project account for `sbatch -A`     (default: p201525)
#   PE_WORK          root of everything new: evaluations, attacks, noise vectors, the MIA reference cache
#                    (default: /data/fs201525/sr44833/pe). optuna_hpo.py reads it as on LUMI.
#   PE_DATA          old permanent root, read           (default: /data/fs201378/sr44833)
#   PE_SCRATCH       old rebuildable root, read         (default: /scratch/fs201378/sr44833)
#   PE_REPO          checkout of pretrain-experiments  (default: /scratch/fs201525/sr44833/code/pretrain-experiments)
#   PE_VENV          virtualenv to activate            (default: /scratch/fs201525/sr44833/venvs/pe-lumi, built by
#                    setup_env.sh with LUMI's package versions; the September venv $PE_SCRATCH/venvs/pe has
#                    transformers 5 and is not used for anything compared with LUMI)
#   PE_PYTHON_MOD    Python module                     (default: Python/3.13.5-GCCcore-14.3.0; not loaded for a uv
#                    venv, which carries its own Python)
#   HF_HOME          HuggingFace cache                 (default: $PE_DATA/hf)
#   FORGET_CACHE_DIR tokenized forget set              (default: $PE_DATA/forget-cache)
#   OUTPUT_ROOT      sweep output root                 (default: $PE_WORK/unlearning-pareto)
#   OLMO_CONFIG      OLMo TrainConfig YAML for the retain stream

export PE_SITE="musica"

PE_PROJECT="${PE_PROJECT:-p201525}"
PE_DATA="${PE_DATA:-/data/fs201378/sr44833}"
PE_SCRATCH="${PE_SCRATCH:-/scratch/fs201378/sr44833}"
export PE_WORK="${PE_WORK:-/data/fs201525/sr44833/pe}"
# The account of every job submitted from a shell or job that sourced this file (2026-12-03). The login sets
# SBATCH_ACCOUNT to the default account, still p201378 (idle QoS only), and Slurm ranks that variable above a
# script's #SBATCH --account: every GPU job whose account was only in its script failed with "Invalid qos
# specification". Command-line -A still wins over these.
export SBATCH_ACCOUNT="$PE_PROJECT" SALLOC_ACCOUNT="$PE_PROJECT" SLURM_ACCOUNT="$PE_PROJECT"

PE_REPO="${PE_REPO:-/scratch/fs201525/sr44833/code/pretrain-experiments}"
PE_VENV="${PE_VENV:-/scratch/fs201525/sr44833/venvs/pe-lumi}"
# EasyBuild module (capital P). Check `module avail python` and override
# PE_PYTHON_MOD if the version has moved.
PE_PYTHON_MOD="${PE_PYTHON_MOD:-Python/3.13.5-GCCcore-14.3.0}"

echo "--- MUSICA environment ---"
echo "  project:  $PE_PROJECT"
echo "  work:     $PE_WORK   (new outputs)"
echo "  scratch:  $PE_SCRATCH   (old code root: venv, OLMo clone)"
echo "  data:     $PE_DATA   (old data root: HF cache, forget cache)"
echo "  repo:     $PE_REPO"
echo "  venv:     $PE_VENV"
echo "  python:   $PE_PYTHON_MOD"

# `return` first: this file is also sourced in a login shell, where `exit` would close the session
module purge
if grep -q "^uv = " "${PE_VENV}/pyvenv.cfg" 2>/dev/null; then
  echo "  (uv venv with its own Python: no module loaded)"
else
  module load "$PE_PYTHON_MOD" || {
    echo "ERROR: could not load $PE_PYTHON_MOD." >&2
    echo "       Run 'module avail python' and export PE_PYTHON_MOD to a listed version." >&2
    return 1 2>/dev/null || exit 1
  }
fi

if [ ! -f "${PE_VENV}/bin/activate" ]; then
  echo "ERROR: no virtualenv at ${PE_VENV}." >&2
  echo "       Submit internal/asc/setup_env.sh first. (If scratch was purged," >&2
  echo "       re-running that job rebuilds it.)" >&2
  return 1 2>/dev/null || exit 1
fi
# shellcheck disable=SC1091
source "${PE_VENV}/bin/activate"

if [ ! -d "$PE_REPO" ]; then
  echo "ERROR: no repository at ${PE_REPO}; clone it there or set PE_REPO." >&2
  return 1 2>/dev/null || exit 1
fi

# Permanent: expensive to regenerate.
export HF_HOME="${HF_HOME:-${PE_DATA}/hf}"
export FORGET_CACHE_DIR="${FORGET_CACHE_DIR:-${PE_DATA}/forget-cache}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${PE_WORK}/unlearning-pareto}"
# The OLMo clone is code, so it sits on scratch with the rest: the fork at LUMI's commit, cloned by setup_env.sh
# into the GPU project (its config is LUMI's byte for byte, md5 48489f7c...)
export OLMO_CONFIG="${OLMO_CONFIG:-/scratch/fs201525/sr44833/code/OLMo/configs/official-0425/OLMo2-1B-stage1.yaml}"
mkdir -p "$HF_HOME" "$OUTPUT_ROOT" "$PE_WORK"

# If MUSICA compute nodes turn out to be firewalled, pre-populate $HF_HOME from
# a login node and uncomment these -- otherwise from_pretrained() and
# load_dataset() hang rather than failing fast:
# export HF_HUB_OFFLINE=1
# export WANDB_MODE=offline

export PYTHONPATH="${PE_REPO}${PYTHONPATH:+:$PYTHONPATH}"
cd "$PE_REPO"

# HF_TOKEN / WANDB_API_KEY. See the header of credentials.sh for the three ways
# to supply a token; nothing is stored in the repo.
# shellcheck disable=SC1091
source "${PE_REPO}/internal/uwiki/credentials.sh"

echo "  python:   $(command -v python)"
echo "  HF_HOME:  $HF_HOME"
echo "  forget:   $FORGET_CACHE_DIR"
echo "  output:   $OUTPUT_ROOT"
echo "--------------------------"
