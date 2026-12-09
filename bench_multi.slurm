#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=l4:2
#SBATCH --mem=16gb
#SBATCH --time=00:15:00
#SBATCH --account=eel4930
#SBATCH --qos=eel4930
#SBATCH --output=logs/multi_gpu_%j.log

module load cuda

nvidia-smi -L

make clean
make NVFLAGS="-O3 -std=c++17 -arch=sm_89 --use_fast_math"

./rocket bench 10240 1 20 --gpus 1
./rocket bench 10240 1 20 --gpus 2
./rocket bench 40960 1 20 --gpus 1
./rocket bench 40960 1 20 --gpus 2
