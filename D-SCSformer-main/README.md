# D-SCSformer: Deep Clustering–assisted Quality Grading and Multivariate Time-Series Forecasting for Peanut Storage

This repository accompanies our manuscript (ID: **foods-4085297**) proposing an end-to-end framework for **peanut quality grading → storage period definition → multi-indicator forecasting**.  
It includes (i) **DCN deep clustering** for scientific quality grading and (ii) the proposed **D-SCSformer** model for multivariate time-series prediction.

---

## 1. Overview

### 1.1 Problem setting
Peanut quality deterioration during storage is driven by coupled **temperature–humidity** conditions and manifests as coordinated changes across multiple indicators (hydrolysis, oxidation, flavor, and physical stability).

### 1.2 Our pipeline
1. **Multi-indicator monitoring** (6 key indicators)
2. **PCA + DCN deep clustering** to obtain **K = 5** quality grades (high-quality → extremely deteriorated)
3. **D-SCSformer** multivariate forecasting to predict the next **~40 days** of indicator trajectories for early warning and warehouse decisions

### 1.3 Key contributions
- A **multi-indicator quality evaluation system** covering hydrolysis, oxidation, flavor, and physical stability.
- **Deep clustering-based grading** that converts deterioration patterns into **actionable grade thresholds and storage windows**.
- A new **D-SCSformer** architecture integrating:
  - **DSW (Dimension-Segment-Wise) embedding** for cross-dimensional dependencies
  - **Statistical feature fusion** (e.g., median and standard deviation) to improve robustness against noise

---

## 2. Dataset & Experimental Design

### 2.1 Storage treatments
- **15 °C / 65% RH**
- **25 °C / 70% RH**
- **35 °C / 75% RH**

Each treatment contains **n = 3** independent biological replicates (250 g per replicate). Samples were collected **daily for 210 days**.

### 2.2 Modeling dataset
For time-series prediction, we construct a daily record per condition (one record per **day × condition**), giving **630 records (210 days × 3 conditions)**.  
We use a **chronological split** of **8:1:1** (train/val/test) to avoid temporal leakage.

### 2.3 Sliding window construction (length = 16 days)
To build supervised samples, the raw records are partitioned using a sliding window of **16 consecutive days**:

- **Window length (L):** 16 days  
- **Stride:** 1 day (overlapping windows)  
- **Labeling:** the target corresponds to the **final day** of each window (no future information is introduced)

**No-crossing rule:** windows are generated **within** each subset (train/val/test) so that a window never crosses subset boundaries.  
Example (T_train=504, T_val=63, T_test=63):
- Train: 504 − 16 + 1 = **489** samples  
- Val: 63 − 16 + 1 = **48** samples  
- Test: 63 − 16 + 1 = **48** samples

**Normalization:** feature scaling parameters are **fit on training only** and applied to validation/test.

---

## 3. Installation

### 3.1 Environment
- Python **3.7**
- Core dependencies (typical):
  - torch==1.7.1
  - numpy==1.23.5
  - pandas==1.5.3
  - scipy==1.10.1
  - scikit-learn==1.2.2
  - matplotlib==3.7.0
  - einops==0.4.0

### 3.2 Install
```bash
pip install -r requirements.txt
```

---

## 4. Training & Evaluation

### 4.1 Reproducibility
- Default random seed: **2021**
- To reduce randomness, each configuration can be repeated across multiple random seeds and reported as **mean ± standard deviation**.

### 4.2 Run example (custom dataset)
Below is an example command for running long-term forecasting with a 16-day window. Adjust `--model` to switch among baselines and our D-SCSformer.

```bash
python run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --data custom \
  --root_path ./ \
  --data_path newShu.csv \
  --features M \
  --target b \
  --seq_len 16 --label_len 16 --pred_len 16 \
  --enc_in 6 --dec_in 6 --c_out 6 \
  --model D-SCSformer \
  --learning_rate 0.001 \
  --train_epochs 1000 \
  --patience 3 \
  --batch_size 32 \
  --d_model 1024 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 512 \
  --factor 3 --dropout 0.1 \
  --trans_data True \
  --date_index SecondOfMinute
```

### 4.3 Metrics
We report:
- **MSE**, **MAE**, **RMSE**, and **R²** for forecasting tasks.
- For multi-class grading / classification, we additionally report **precision/recall/F1** (macro-average and weighted-average) and confusion matrices when applicable.

---

## 5. Hyperparameters (default / main experiments)

| Category | Hyperparameter | Value |
|---|---:|---:|
| Reproducibility | random seed | 2021 |
| Data | window length (`seq_len`) | 16 |
| Data | label length (`label_len`) | 16 |
| Data | prediction length (`pred_len`) | 16 |
| Optimization | optimizer LR (`learning_rate`) | 0.001 |
| Optimization | batch size (`batch_size`) | 32 |
| Optimization | max epochs (`train_epochs`) | 1000 |
| Optimization | early stop patience (`patience`) | 3 |
| Transformer | model width (`d_model`) | 1024 |
| Transformer | FFN dim (`d_ff`) | 512 |
| Transformer | heads (`n_heads`) | 8 |
| Transformer | encoder layers (`e_layers`) | 2 |
| Transformer | decoder layers (`d_layers`) | 1 |
| Transformer | attention factor (`factor`) | 3 |
| Regularization | dropout | 0.1 |
| D-SCSformer | origin coef (`orgin_coef`) | 1.0 |
| D-SCSformer | revin coef (`revin_coef`) | 0.0 |
| D-SCSformer | convd coef (`convd_coef`) | 1.0 |
| D-SCSformer | conv kernel size (`kernel_size`) | 3 |

> Note: Baseline models (LSTM, Autoformer, FEDformer, etc.) are run under the same data split and windowing protocol, and can be tuned under a unified hyperparameter search space for fair comparison.

---

## 6. Citation

If you use this code, please cite our manuscript:

```bibtex
@article{ds_scsformer_foods_2026,
  title   = {Deep Clustering–assisted Quality Grading and Multivariate Time-Series Forecasting for Peanut Storage via D-SCSformer},
  journal = {Foods (under review)},
  year    = {2026}
}
```

---

## 7. Acknowledgements
This work builds upon the Transformer forecasting ecosystem and prior multivariate time-series baselines (e.g., Autoformer, FEDformer, Crossformer) and clustering literature.
