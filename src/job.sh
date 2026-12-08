#!/bin/bash
#SBATCH --job-name=persona
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

#usage, from the repo folder (make the logs folder first):
#sbatch --partition=h200 --gres=gpu:h200:1 src/job.sh run

STAGE=$1
export SCR=/scratch/$USER
export HF_HOME=$SCR/hf_cache
export HF_HUB_DISABLE_XET=1
export WORK=$HOME/persona_run
CODE_DIR=${CODE_DIR:-$SLURM_SUBMIT_DIR/src}
source $SCR/venvs/vllm/bin/activate

#models are already downloaded, so only the seeds stage needs the internet
if [ "$STAGE" != "seeds" ]; then export HF_HUB_OFFLINE=1; fi

echo "node: $(hostname)  stage: $STAGE  start: $(date)"
nvidia-smi -L
python "$CODE_DIR/pipeline.py" "$STAGE"
echo "end: $(date)"
