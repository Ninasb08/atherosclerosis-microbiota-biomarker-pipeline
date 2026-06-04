#!/bin/bash

#SBATCH -J fecal_biomarkers_v6
#SBATCH --output=logs/fecal_orf_%J.out
#SBATCH --error=logs/fecal_orf_%J.err
#SBATCH --time=5-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --constraint=cal

set -euo pipefail

# Limitar threads BLAS (buena práctica en HPC)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

# Entorno python
module purge
module load python/3.9.13
source ~/atherosclerosis-project/biomarkers/.venv/bin/activate

# Rutas
WORKDIR="$HOME/atherosclerosis-project/biomarkers/microbiota-fecal"
DATADIR="$WORKDIR/data-extra/out_preproc"
LOGDIR="$WORKDIR/logs"
SCRIPT="$WORKDIR/src/v6_orf_fecal_biomarkers.py"

# OUTDIR único por job
OUTDIR="$WORKDIR/results/run_${SLURM_JOB_ID}"
mkdir -p "$LOGDIR" "$OUTDIR"
ln -sfn "$OUTDIR" "$WORKDIR/results/latest"

cd "$WORKDIR"

python "$SCRIPT" \
  --abund   "$DATADIR/abundancias_mfecal.tsv" \
  --meta    "$DATADIR/metadata_mfecal.tsv" \
  --tax     "$DATADIR/taxonomia_mfecal.tsv" \
  --outdir  "$OUTDIR" \
  --pseudocount 1e-6 \
  --prevalence-min 10 \
  --topk-var 300 \
  --cv-splits 5 \
  --perm-n-repeats 5 \
  --seed 42 \
  --max-features 0.42 \
  --balance bagging \
  --balance-repeats 30 \
  --balance-target min \
  --decode argmax \
  --n-estimators 1000 \
  --min-samples-leaf 2