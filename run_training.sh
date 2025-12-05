#!/bin/bash
# Training script to run in background on server

# Navigate to the working directory
cd /home/Sandeep/aadit_rohan

# Run the training script and save output to log file
# This will run even after you disconnect
nohup python train_coughvid_complete.py > training_output.log 2>&1 &

# Print the process ID
echo "Training started in background with PID: $!"
echo "To monitor progress: tail -f /home/Sandeep/aadit_rohan/training_output.log"
echo "To check if still running: ps aux | grep train_coughvid_complete.py"
