#!/bin/bash
#SBATCH --job-name=bwfwd
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH -o /home/student/u430026290/audio_df_logs/bwfwd_%j.out
#SBATCH -e /home/student/u430026290/audio_df_logs/bwfwd_%j.err
set -euo pipefail
OMP_NUM_THREADS=64 /home/student/u430026290/exp/audio_df/venv/bin/python /home/student/u430026290/exp/audio_df/01_code/bench_fwd.py
