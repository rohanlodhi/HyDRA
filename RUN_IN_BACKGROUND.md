# 🚀 Running Training in Background (Laptop Can Be Closed!)

## Quick Start - Choose One Method:

### **Method 1: Using TMUX** ⭐ **RECOMMENDED**

```bash
cd /home/Sandeep/aadit_rohan
./run_training_tmux.sh
```

**Advantages:**
- ✅ Can monitor training in real-time
- ✅ Can detach/reattach anytime
- ✅ Training continues even if laptop disconnects
- ✅ Can interact with the process

**To check progress:**
```bash
tmux attach -t coughvid_training
```

**To detach (leave it running):**
Press `Ctrl+B`, then press `D`

---

### **Method 2: Using NOHUP** (Simplest)

```bash
cd /home/Sandeep/aadit_rohan
./run_training.sh
```

**Advantages:**
- ✅ Simplest method
- ✅ No additional software needed
- ✅ Logs everything to file

**To check progress:**
```bash
tail -f /home/Sandeep/aadit_rohan/training_output.log
```

---

### **Method 3: Using Screen** (Alternative to tmux)

```bash
# Start screen session
screen -S coughvid_training

# Run training
cd /home/Sandeep/aadit_rohan
python train_coughvid_complete.py 2>&1 | tee training_output.log

# Detach: Press Ctrl+A, then D
```

**To reattach:**
```bash
screen -r coughvid_training
```

---

## 📊 Monitoring Training Progress

### **Option 1: View log file**
```bash
tail -f /home/Sandeep/aadit_rohan/training_output.log
```

### **Option 2: Check if process is running**
```bash
ps aux | grep train_coughvid_complete.py
```

### **Option 3: Monitor GPU usage**
```bash
watch -n 1 nvidia-smi
```

### **Option 4: Check saved files**
```bash
ls -lh /mnt/sda/aadit_rohan/best_model.pth
cat /mnt/sda/aadit_rohan/training_history.json
```

---

## 🔧 Troubleshooting

### **If tmux is not installed:**
```bash
# Ubuntu/Debian
sudo apt-get install tmux

# CentOS/RHEL  
sudo yum install tmux
```

### **If screen is not installed:**
```bash
# Ubuntu/Debian
sudo apt-get install screen

# CentOS/RHEL
sudo yum install screen
```

### **To kill a stuck training process:**
```bash
# Find the process ID
ps aux | grep train_coughvid_complete.py

# Kill it (replace XXXX with actual PID)
kill -9 XXXX

# Or kill the tmux session
tmux kill-session -t coughvid_training
```

---

## 📁 Output Files

Training will create these files in `/mnt/sda/aadit_rohan/`:

- `best_model.pth` - Best model checkpoint
- `training_history.json` - Metrics per epoch
- `test_results.json` - Final test results
- `training_curves.png` - Visualization plots
- `coughvid_processed/` - Processed dataset

Log file location:
- `/home/Sandeep/aadit_rohan/training_output.log`

---

## ⏱️ Expected Training Time

With **NVIDIA RTX A4500 GPU**:
- **~2-4 hours** for 50 epochs
- **~3-5 minutes per epoch**

Progress will be saved after each epoch, so you can stop and resume if needed.

---

## ✅ Workflow Example

```bash
# 1. Start training
cd /home/Sandeep/aadit_rohan
./run_training_tmux.sh

# 2. Close laptop, go home, go to sleep... 😴

# 3. Later, check if it's done
tmux attach -t coughvid_training

# 4. If still running, detach again
# Press: Ctrl+B, then D

# 5. When complete, check results
ls -lh /mnt/sda/aadit_rohan/best_model.pth
cat /mnt/sda/aadit_rohan/training_history.json
```

---

## 🎯 Which Method Should I Use?

| Method | Best For | Complexity |
|--------|----------|------------|
| **tmux** | Interactive monitoring, can attach/detach | Medium |
| **nohup** | Simple fire-and-forget | Easy |
| **screen** | Similar to tmux, slightly older | Medium |

**Recommendation:** Use **tmux** if you want to check progress occasionally. Use **nohup** if you just want to start it and check the log file later.

---

## 🔄 How to Resume if Training Stops

The current script doesn't have checkpointing for resume, but it saves the best model after each epoch. If training stops, you can:

1. Check which epoch it stopped at in the log
2. The best model so far is saved in `best_model.pth`
3. You can modify the script to resume from the last epoch if needed

---

## 🎉 You're All Set!

Just run one of the scripts and your training will continue even after you:
- Close your laptop ✅
- Disconnect from SSH ✅
- Go to sleep ✅
- Go to another city ✅

The server will keep training! 🚀
