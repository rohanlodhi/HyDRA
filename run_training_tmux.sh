#!/bin/bash
# Training script using tmux (recommended for interactive monitoring)

# Check if tmux is installed
if ! command -v tmux &> /dev/null; then
    echo "tmux not found. Installing..."
    # Uncomment the appropriate line for your system
    # sudo apt-get install -y tmux  # For Ubuntu/Debian
    # sudo yum install -y tmux      # For CentOS/RHEL
fi

# Create a new tmux session named 'coughvid_training'
tmux new-session -d -s coughvid_training

# Send commands to the tmux session
tmux send-keys -t coughvid_training "cd /home/Sandeep/aadit_rohan" C-m
tmux send-keys -t coughvid_training "python -u train_simple.py 2>&1 | tee training_output.log" C-m

echo "=========================================="
echo "Training started in tmux session: coughvid_training"
echo "=========================================="
echo ""
echo "To attach and view progress:"
echo "  tmux attach -t coughvid_training"
echo ""
echo "To detach from session (while inside tmux):"
echo "  Press: Ctrl+B, then D"
echo ""
echo "To check if session is running:"
echo "  tmux ls"
echo ""
echo "To kill the session:"
echo "  tmux kill-session -t coughvid_training"
echo ""
echo "Training output is also being saved to:"
echo "  /home/Sandeep/aadit_rohan/training_output.log"
echo "=========================================="
