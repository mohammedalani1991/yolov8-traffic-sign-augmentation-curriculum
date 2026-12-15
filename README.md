# Augmentation strength and curriculum ordering for YOLOv8 traffic-sign detection

Training and evaluation code for the revision experiments of *"Augmentation Strength Matters More Than Curriculum Ordering for Weather-Robust Real-Time Traffic Sign Detection: A Controlled YOLOv8 Study"*.

The experiments compare fixed augmentation policies with progressive, reversed and shuffled schedules under one software stack, one warm-up and learning-rate schedule, and one epoch budget per dataset.

## Contents

| Path | Description |
|---|---|
| `exp3.py` | Data preparation, training, logging, corruption generation and evaluation |
| `notebooks/exp3-revision.ipynb` | The Kaggle notebook as run, with its output. Its single cell writes `exp3.py` and starts it. The saved run is job `nf2` |
| `requirements.txt` | Main package versions |
| `results/` | Per-seed results and run records for all jobs (see [Included results](#included-results)) |

## Datasets

The datasets are not redistributed here. Please follow the terms of each source.

| Dataset | Source | Model | Epochs (L0 / L1 / L2 phases) |
|---|---|---|---|
| D1, 15 classes | Kaggle [`pkdarabi/cardetection`](https://www.kaggle.com/datasets/pkdarabi/cardetection) | YOLOv8n | 40 (10 / 15 / 15) |
| D2, 55 classes | Kaggle [`raduoprea/traffic-signs`](https://www.kaggle.com/datasets/raduoprea/traffic-signs) | YOLOv8s | 50 (12 / 18 / 20) |
| D3, CCTSDB 2021 | [Google Drive folder](https://drive.google.com/drive/folders/14Km2W-5hbixXDfz7WSqW_Rx7O5m8ZMFn), downloaded by the script | YOLOv8s | 30 (7 / 11 / 12) |

How each split is used:

- **D1:** checkpoints are selected on the validation split. Results are reported on the official test split and six corrupted copies of it.
- **D2:** the validation split is divided into a `select` half (checkpoint selection) and a `report` half (reported results). Near-duplicate images (dHash, Hamming distance ≤ 8) are grouped first, and each group goes to one half.
- **D3:** 10% of the training images are held out for checkpoint selection. Results are reported on the positive test images, overall and by weather condition, and on the negative scenes for false positives.

## Training configurations

Full parameter values are in `LEVELS` and `arm_plan()` in `exp3.py`.

| Name | Policy |
|---|---|
| `default` | Ultralytics default augmentation |
| `L0`, `L1`, `L2`, `L3` | Fixed policy of increasing strength |
| `cont` | L0 → L1 → L2 in one continuous run |
| `rev` | L2 → L1 → L0 in one continuous run |
| `shuf` | Same number of epochs per level as `cont`, in shuffled order |
| `naive` | Three chained runs: L0, L1, L2 |
| `L2restart` | Three chained runs, all at L2 (cost of restarting) |
| `P` / `G` | Default plus the L2 photometric settings / L2 rotation, translation, shear and perspective |
| `M` | Default plus the L2 scale range and MixUp |
| suffix `_nf` | Horizontal flips disabled |

Shared settings: image size 640, batch 16, `optimizer="auto"`, `lrf=0.01`, 3 warm-up epochs, deterministic mode, and mosaic and MixUp disabled for the last 10 epochs of each training run. In the chained configurations these settings apply to each of the three runs separately, and each phase starts a new run from the previous phase's `best.pt`.

**Checkpoint selection:** Ultralytics' `best.pt` on the selection split. For chained configurations, it is the `best.pt` of the last phase.

## Running the experiments

### On Kaggle

1. Import `notebooks/exp3-revision.ipynb`, choose **GPU T4 x2** and turn Internet on.
2. Attach the datasets the job needs.
3. Set `JOB` at the top of the cell, then choose **Save & Run All (Commit)**.

| Job | Runs | Seeds | Data | Approx. time |
|---|---|---|---|---|
| `d2` | Core configurations, `P` and `G` | 0, 1, 2 | D2 | 9 h |
| `d1` | Core configurations | 0, 1, 2 | D1 | 8 h |
| `sweep` | `L0`, `L1` and `L3` on D1 and D2; `M` on D2 only | 0, 1, 2 | D1, D2 | 8 h |
| `d2x` | Core configurations except `naive`, plus `P` and `G` | 3, 4 | D2 | 5 h |
| `nf2` | `default_nf`, `L2_nf`, `cont_nf` | 2 | D2 | 1.5 h |
| `d3a` | `default`, `L2`, `cont`, `rev`, `shuf` (seed 0); `default`, `L2`, `cont` (seed 1) | 0, 1 | D3 | 9 h |
| `d3b` | Remaining D3 runs, and the D2 no-flip runs | 0, 1, 2 | D3, D2 | 10.5 h |

The core configurations are `default`, `L2`, `cont`, `rev`, `shuf`, `naive` and `L2restart`.

Runs that would not fit in the session limit are skipped. To continue, attach the earlier output as an input and run the same job again. Finished runs are not repeated.

### On another Linux machine

```bash
pip install -r requirements.txt
export EXP_INPUT_ROOT=/path/to/datasets    # searched for each dataset's data.yaml
export EXP_OUT=/path/to/empty_folder/exp3
export EXP_CLEANUP=0
export EXP_JOB=d2
python exp3.py
```

> **Warning:** keep `EXP_CLEANUP=0` outside Kaggle. With the default value of `1`, the script deletes everything in the parent folder of `EXP_OUT` at the end, except its own result files.

Other options: `EXP_TIME_LIMIT_H` sets the time limit in hours (default 11.2), `EXP_ONLY` limits a job to named runs such as `cont_s0,L2_s0`, and `CCTSDB_ROOT` points to a local copy of CCTSDB 2021.

## Synthetic corruptions

There are six conditions: light and heavy fog, light and heavy rain, low light, and low contrast. Labels are unchanged and images are saved as JPEG at quality 95.

The random generator for each image is seeded with the first 8 hexadecimal digits of `MD5("<file name>|<condition>")`, so every model is tested on the same corrupted images. For rain, the streak mask is blurred with a 3×3 Gaussian kernel and blended at 0.6 opacity toward intensity 220. The result is clipped to 0–255. See `fog()`, `rain()`, `low_light()` and `low_contrast()` in `exp3.py`.

## Output of a run

For each run, the script saves:

- `plan.json`: augmentation level for each epoch or phase, with all parameter values
- `trace.jsonl`: transforms seen in the data-loader workers, learning rate of each parameter group, optimizer update count and EMA state
- `eval.json`: clean, corrupted and per-class results
- `pred_*.npz`: per-image predictions
- Ultralytics `args.yaml` and `results.csv`

Trained weights are saved separately in `exp3_<job>_weights.zip`.

## Included results

All seven jobs are included: 109 training runs, each with its own configuration, dataset and seed. `<job>` is the job name from the table above.

| File in `results/` | Description |
|---|---|
| `all_results_long_<job>.csv` | Results per dataset, configuration, seed and split. `map50` and `map` (mAP@0.5:0.95) are percentages |
| `run_records_<job>.zip` | For every run: `plan.json`, `trace.jsonl`, `eval.json` (including per-class results), `args.yaml`, `results.csv` and confusion matrices. D3 runs also include the scores on the negative scenes |
| `environment_<job>.json` | Hardware and full package list |
| `manifest_<dataset>.csv.gz` | File name, size and MD5 of every image in each split |
| `D2_val_grouped_split.json` | The D2 `select` / `report` split |
| `D1_train_vs_test.json`, `D2_train_vs_report.json`, `D3_train_vs_test.json` | Near-duplicate check between the training and evaluation images (dHash) |
| `cctsdb_validation.json` | Check of the CCTSDB 2021 image and box counts |
| `latency_d1.json`, `latency_d2.json`, `latency_d3a.json` | Batch-1 latency on a Tesla T4, including pre- and post-processing |

Per-dataset seeds:

- **D1:** seeds 0–2 for all configurations.
- **D2:** seeds 0–4 for `default`, `L2`, `cont`, `rev`, `shuf`, `L2restart`, `P` and `G`; seeds 0–2 for the others. Seeds 3 and 4 were added after the first three seeds had been run.
- **D3:** seeds 0–2 for all configurations.

Jobs `d1` and `d2` were run with a slightly earlier version of `exp3.py`. The later changes only added jobs `d2x` and `nf2`, recorded the near-duplicate distance of each image, and left training plots out of the result archive. The training and evaluation code is the same for all jobs.

The trained weights of all 109 runs and the per-image predictions (`pred_*.npz`) are attached to the [v1.0 release](https://github.com/mohammedalani1991/yolov8-traffic-sign-augmentation-curriculum/releases/tag/v1.0). To evaluate the predictions, first build the ground truth: `exp3.py` writes it as `gt_<dataset>.json.gz` when it prepares the datasets.
