#!/bin/bash
#SBATCH --job-name=bwgpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH -o /home/student/u430026290/audio_df_logs/bwgpu_%j.out
#SBATCH -e /home/student/u430026290/audio_df_logs/bwgpu_%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
/home/student/u430026290/exp/audio_df/venv/bin/python /home/student/u430026290/exp/audio_df/01_code/bench_gpu.py
