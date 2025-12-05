# 📦 SERVER UPLOAD - Complete Notebook Version

## What to Upload (2 Items!)

### **1. The Jupyter Notebook:**
✅ `train_coughvid_complete.ipynb` ⭐ **THIS IS ALL YOU NEED!**

### **2. The Raw Data:**
✅ **Entire `coughvid/` folder** with all .json and audio files

**That's it!** Everything else is in the notebook.

---

## Server Structure

Upload to your server so it looks like this:

```
/mnt/sda/aadit_rohan/
├── train_coughvid_complete.ipynb    ← Upload this
└── coughvid/                         ← Upload this folder
    ├── *.json
    ├── *.webm
    └── *.ogg
```

---

## How to Run on Server

### **Step 1: Upload Files**

```bash
# Option A: Using scp
scp train_coughvid_complete.ipynb user@server:/mnt/sda/aadit_rohan/
scp -r coughvid/ user@server:/mnt/sda/aadit_rohan/

# Option B: Using web upload
# Just upload the notebook and coughvid folder via web interface
```

### **Step 2: SSH into Server**

```bash
ssh user@server
cd /mnt/sda/aadit_rohan
```

### **Step 3: Install Dependencies (One Time)**

```bash
pip install torch torchaudio timm numpy pandas scikit-learn tqdm matplotlib seaborn
```

**Or if you have the requirements.txt:**
```bash
pip install -r requirements.txt
```

### **Step 4: Start Jupyter**

```bash
# Start Jupyter Notebook
jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser

# Or if you have Jupyter Lab
jupyter lab --ip=0.0.0.0 --port=8888 --no-browser
```

**You'll see output like:**
```
http://127.0.0.1:8888/?token=abc123def456...
```

### **Step 5: Access Notebook**

**From your local machine:**
```bash
# Create SSH tunnel
ssh -L 8888:localhost:8888 user@server
```

**Then open in your browser:**
```
http://localhost:8888
```

Paste the token when prompted, or use the full URL from Step 4.

### **Step 6: Run the Notebook!**

1. Open `train_coughvid_complete.ipynb`
2. Click "Run All" or run cells one by one
3. Watch the progress bars!

---

## What the Notebook Does

### **Cell 1-2:** Setup
- Imports all libraries
- Sets configuration (already set to `/mnt/sda/aadit_rohan`)

### **Cell 3:** Data Preparation
- Loads all JSON metadata
- Filters samples
- Creates labels
- Splits into train/val/test
- Copies files to `coughvid_processed/`

**This creates:**
```
/mnt/sda/aadit_rohan/coughvid_processed/
├── train/
├── val/
├── test/
└── *_metadata.csv
```

### **Cell 4-5:** Dataset & Dataloaders
- Defines PyTorch Dataset
- Creates train/val/test loaders
- Shows sample counts

### **Cell 6-7:** Model Setup
- Calculates class weights
- Creates ViT-based model
- Sets up optimizer and loss

### **Cell 8:** **TRAINING** ⭐
- **This cell takes several hours!**
- Shows progress bars with loss and accuracy
- Saves best model automatically
- Updates every epoch

### **Cell 9:** Test Evaluation
- Loads best model
- Evaluates on test set
- Shows classification report
- Saves results

### **Cell 10:** Visualization
- Plots training curves
- Saves figure

---

## During Training (Cell 8)

You'll see output like:

```
======================================================================
Starting Training
======================================================================

Epoch [1/50]
----------------------------------------------------------------------
Training:   45%|████▌     | 68/150 [01:15<01:30, loss=0.82, acc=65.2%]
```

**Key indicators:**
- ✅ Progress bar shows percentage and time
- ✅ Real-time loss and accuracy
- ✅ "Saved best model" appears when validation improves

**This cell runs for 2-8 hours depending on GPU!**

---

## After Training

Files created in `/mnt/sda/aadit_rohan/`:
- `best_model.pth` - Best model
- `training_history.json` - Metrics per epoch
- `test_results.json` - Final results
- `training_curves.png` - Visualization

**Download them:**
```bash
scp user@server:/mnt/sda/aadit_rohan/best_model.pth ./
scp user@server:/mnt/sda/aadit_rohan/*.json ./
scp user@server:/mnt/sda/aadit_rohan/training_curves.png ./
```

---

## Advantages of Notebook Version

✅ **Visual Progress** - See training in real-time with progress bars
✅ **Cell-by-Cell** - Run step by step, inspect outputs
✅ **Interactive** - Can stop, check variables, resume
✅ **Debugging** - Easy to debug if something goes wrong
✅ **All-in-One** - Everything in one file
✅ **No Scripts** - No need to manage multiple .py files

---

## Troubleshooting

### "Jupyter not found"
```bash
pip install jupyter
```

### "CUDA out of memory" during training (Cell 8)
Edit Cell 2, change:
```python
BATCH_SIZE = 16  # Change to 8 or 4
```

Then restart kernel and run all cells again.

### Can't access Jupyter on browser
Make sure you:
1. Created SSH tunnel: `ssh -L 8888:localhost:8888 user@server`
2. Jupyter is running on server
3. Using correct port (8888)

### Training is slow
- Check GPU available: `nvidia-smi` in terminal
- If no GPU, training will take days
- Consider smaller batch size

---

## Quick Commands Summary

```bash
# 1. Upload to server
scp train_coughvid_complete.ipynb user@server:/mnt/sda/aadit_rohan/
scp -r coughvid/ user@server:/mnt/sda/aadit_rohan/

# 2. SSH to server
ssh user@server

# 3. Install dependencies (one time)
pip install torch torchaudio timm numpy pandas scikit-learn tqdm matplotlib seaborn jupyter

# 4. Start Jupyter
cd /mnt/sda/aadit_rohan
jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser

# 5. On local machine (new terminal)
ssh -L 8888:localhost:8888 user@server

# 6. Open browser
# Go to: http://localhost:8888
# Open: train_coughvid_complete.ipynb
# Click: Run All
```

---

## 🎉 That's It!

**Upload 2 items → Run cells → Wait for training → Download results**

**The notebook handles everything else automatically!**

---

## Success Checklist

- [ ] Uploaded `train_coughvid_complete.ipynb` to `/mnt/sda/aadit_rohan/`
- [ ] Uploaded `coughvid/` folder to `/mnt/sda/aadit_rohan/`
- [ ] Installed dependencies
- [ ] Started Jupyter server
- [ ] Opened notebook in browser
- [ ] Running cells (or "Run All")
- [ ] Watching progress bars
- [ ] Training complete (several hours later)
- [ ] Downloaded results

**Good luck!** 🚀
