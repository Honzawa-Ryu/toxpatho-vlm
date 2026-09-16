#!/bin/bash
#SBATCH --partition=small-creator
#SBATCH --time=01:00:00
#SBATCH --output=build_%J.log
#SBATCH --mem=100G
#SBATCH --cpus-per-task=16

rm -f env/env.sif

apptainer build env/env.sif env/env.def

if [ $? -eq 0 ]; then
    echo "Build successful!"
else
    echo "Build failed..."
    exit 1
fi
