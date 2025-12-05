# ✅ FINAL UPLOAD LIST - Notebook Version

## 📦 What to Upload (2 Items)

1. **`train_coughvid_complete.ipynb`** ⭐ (The complete notebook)
2. **`coughvid/`** folder (All raw data)

**Upload to:** `/mnt/sda/aadit_rohan/` on your server

---

## 🚀 Quick Start Commands

```bash
# On server:
pip install torch torchaudio timm numpy pandas scikit-learn tqdm matplotlib seaborn jupyter
cd /mnt/sda/aadit_rohan
jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser

# On local machine (new terminal):
ssh -L 8888:localhost:8888 user@server

# In browser:
# Open: http://localhost:8888
# Click: Run All in the notebook
```

---

## ✨ What the Notebook Does (All Automatic!)

1. **Cell 1-2:** Setup and configuration
2. **Cell 3:** Prepare dataset (creates train/val/test)
3. **Cell 4-5:** Load data
4. **Cell 6-7:** Create model
5. **Cell 8:** **TRAIN** (2-8 hours with progress bars!) ⏰
6. **Cell 9:** Test evaluation
7. **Cell 10:** Plot results

**Just click "Run All" and watch the progress!**

---

## 📊 Expected Output

During training (Cell 8):
```
Epoch [1/50]
Training: 45%|████▌     | 68/150 [01:15<01:30, loss=0.82, acc=65.2%]
✓ Saved best model (Val Acc: 68.45%)
```

Files created:
- `best_model.pth`
- `training_history.json`
- `test_results.json`
- `training_curves.png`

All in `/mnt/sda/aadit_rohan/`

---

## 🔧 If Issues

**CUDA out of memory?**
- Edit Cell 2: Change `BATCH_SIZE = 16` to `BATCH_SIZE = 8`
- Restart kernel, run all again

**Can't access Jupyter?**
- Check SSH tunnel is running
- Verify Jupyter is running on server

---

## 📖 Full Documentation

Read: **`NOTEBOOK_UPLOAD_GUIDE.md`** for complete instructions

---

**That's it! Just upload 2 items and run the notebook.** 🎉
