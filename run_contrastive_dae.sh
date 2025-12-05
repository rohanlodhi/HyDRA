#!/bin/bash
# ============================================================================
# Background Training Script for Contrastive DAE
# ============================================================================
# This script runs the training in the background so you can disconnect from SSH
# and the training will continue on the server.
#
# Usage Options:
#   1. Using nohup (simplest):
#      ./run_contrastive_dae.sh nohup
#
#   2. Using tmux (recommended - can reattach later):
#      ./run_contrastive_dae.sh tmux
#
#   3. Using screen (alternative to tmux):
#      ./run_contrastive_dae.sh screen
#
# To check training progress:
#   - nohup: tail -f training_contrastive_dae.log
#   - tmux:  tmux attach -t contrastive_dae
#   - screen: screen -r contrastive_dae
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="${SCRIPT_DIR}/train_contrastive_dae.py"
LOG_FILE="${SCRIPT_DIR}/training_contrastive_dae.log"
SESSION_NAME="contrastive_dae"

# Check if Python script exists
if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "Error: $PYTHON_SCRIPT not found!"
    exit 1
fi

# Get the run method
METHOD="${1:-nohup}"

echo "=============================================="
echo "Contrastive DAE Training"
echo "=============================================="
echo "Script: $PYTHON_SCRIPT"
echo "Log: $LOG_FILE"
echo "Method: $METHOD"
echo "=============================================="

case "$METHOD" in
    nohup)
        echo "Starting training with nohup..."
        echo "Training will continue even after you disconnect from SSH."
        echo ""
        echo "To monitor progress:"
        echo "  tail -f $LOG_FILE"
        echo ""
        echo "To check if still running:"
        echo "  ps aux | grep train_contrastive_dae"
        echo ""
        nohup python3 "$PYTHON_SCRIPT" > "$LOG_FILE" 2>&1 &
        PID=$!
        echo "Training started with PID: $PID"
        echo $PID > "${SCRIPT_DIR}/training.pid"
        echo ""
        echo "To stop training:"
        echo "  kill $PID"
        echo "  # or: kill \$(cat ${SCRIPT_DIR}/training.pid)"
        ;;
    
    tmux)
        # Check if tmux is installed
        if ! command -v tmux &> /dev/null; then
            echo "tmux is not installed. Install with: sudo apt install tmux"
            exit 1
        fi
        
        # Kill existing session if any
        tmux kill-session -t "$SESSION_NAME" 2>/dev/null
        
        echo "Starting training in tmux session: $SESSION_NAME"
        echo ""
        echo "To attach to the session (see live output):"
        echo "  tmux attach -t $SESSION_NAME"
        echo ""
        echo "To detach from session (keep training running):"
        echo "  Press Ctrl+B, then D"
        echo ""
        echo "To kill the training:"
        echo "  tmux kill-session -t $SESSION_NAME"
        echo ""
        
        tmux new-session -d -s "$SESSION_NAME" "python3 $PYTHON_SCRIPT 2>&1 | tee $LOG_FILE; echo 'Training complete. Press Enter to exit.'; read"
        echo "Training started in tmux session: $SESSION_NAME"
        ;;
    
    screen)
        # Check if screen is installed
        if ! command -v screen &> /dev/null; then
            echo "screen is not installed. Install with: sudo apt install screen"
            exit 1
        fi
        
        # Kill existing screen if any
        screen -S "$SESSION_NAME" -X quit 2>/dev/null
        
        echo "Starting training in screen session: $SESSION_NAME"
        echo ""
        echo "To attach to the session (see live output):"
        echo "  screen -r $SESSION_NAME"
        echo ""
        echo "To detach from session (keep training running):"
        echo "  Press Ctrl+A, then D"
        echo ""
        echo "To kill the training:"
        echo "  screen -S $SESSION_NAME -X quit"
        echo ""
        
        screen -dmS "$SESSION_NAME" bash -c "python3 $PYTHON_SCRIPT 2>&1 | tee $LOG_FILE; echo 'Training complete. Press Enter to exit.'; read"
        echo "Training started in screen session: $SESSION_NAME"
        ;;
    
    *)
        echo "Unknown method: $METHOD"
        echo "Usage: $0 [nohup|tmux|screen]"
        exit 1
        ;;
esac

echo ""
echo "=============================================="
echo "You can now safely disconnect from SSH!"
echo "=============================================="
