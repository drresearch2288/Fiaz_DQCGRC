# DQCGRC: Dynamic Quantum-Classical Graph Reservoir Computing

Continual learning for ECG classification across hospital datasets. This repository holds the code, the fixed
train/validation/test split and the result files of the study.

DQCGRC learns three public 12-lead ECG datasets one after another and labels each recording as Normal, atrial
fibrillation (AF), premature ventricular contraction (PVC) or bundle branch block (BBB). The experiment measures
how much is forgotten along the way, and what each part of the model contributes.

![Architecture of DQCGRC](docs/architecture.png)

## Method

1. **Beat encoder:** a small 1D residual CNN gives 128 values for every heartbeat.
2. **Beat graph:** attention links each heartbeat to the most similar heartbeats of the same recording (k = 2, 4, 8).
3. **Reservoir:** 256 fixed random units with four leaking rates (0.2, 0.4, 0.7, 1.0) run over the heartbeats. They are never trained.
4. **Continual learning:** a memory of 500 earlier training recordings, with the network's own earlier class scores for them (replay with distillation).
5. **Feature selection:** a simulated 16-qubit QAOA circuit (3 layers, XY mixer) picks 4 features in each of 8 blocks, so 32 of 128. It starts from the circuit angles of the previous task.
6. **Read-out:** a closed-form ridge model maps the 32 features to the class scores.

## Results

Average over the three test sets after the last task, mean ± SD over 5 seeds. Backward transfer (BWT) measures
forgetting: closer to zero means less was forgotten.

| Model | Accuracy | Macro F1 | PVC recall | BWT |
|---|---|---|---|---|
| **DQCGRC** | 0.957 ± 0.003 | 0.922 ± 0.005 | 0.864 ± 0.012 | −0.007 ± 0.005 |
| DER++ | 0.956 ± 0.002 | 0.920 ± 0.004 | 0.828 ± 0.015 | −0.003 ± 0.003 |
| Experience Replay | 0.955 ± 0.003 | 0.915 ± 0.006 | 0.858 ± 0.014 | −0.015 ± 0.003 |
| EWC | 0.940 ± 0.002 | 0.896 ± 0.003 | 0.862 ± 0.007 | −0.034 ± 0.004 |
| Fine-tuning | 0.938 ± 0.002 | 0.892 ± 0.003 | 0.880 ± 0.004 | −0.042 ± 0.003 |
| DQCGRC, joint training (reference) | 0.964 ± 0.001 | 0.932 ± 0.003 | 0.871 ± 0.007 | n/a |
| CNN, joint training (reference) | 0.964 ± 0.001 | 0.933 ± 0.002 | 0.859 ± 0.008 | n/a |

- DQCGRC is better than fine-tuning and EWC in accuracy, macro F1 and forgetting.
- It is level with Experience Replay and DER++. The small differences in accuracy and macro F1 are not statistically
  reliable. DQCGRC has about one quarter of their trainable parameters (384,444 against 1,543,620).
- Replay and distillation reduce forgetting. Removing the reservoir or the graph, or choosing the 32 features
  at random, makes no measurable difference to classification.
- Starting QAOA from the previous task's angles needs 22 evaluations to converge instead of 156, and 143 instead of 277 in total.
- QAOA is simulated on an ordinary computer. A block has only 1,820 valid choices, so the exact answer is known and
  no quantum advantage is claimed.

All 20 models, including the full ablation, are in
[`results/tables/table4_5_all_models.csv`](results/tables/table4_5_all_models.csv).

## Data

The program downloads the recordings from PhysioNet. They are not stored in this repository.

| Task | Source | Recordings used | Train / validation / test |
|---|---|---|---|
| 1 | [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) | 10,123 | 7,052 / 1,552 / 1,519 |
| 2 | Chapman-Shaoxing, from [ecg-arrhythmia 1.0.0](https://physionet.org/content/ecg-arrhythmia/1.0.0/) | 3,353 | 2,347 / 503 / 503 |
| 3 | CPSC 2018, CPSC-Extra and Georgia from [Challenge 2021](https://physionet.org/content/challenge-2021/1.0.3/), and Ningbo from ecg-arrhythmia 1.0.0 | 14,700 | 10,290 / 2,205 / 2,205 |

- Task 3 leaves out PTB-XL and Chapman-Shaoxing, because the Challenge 2021 data already contain them.
- Recordings with none of the four labels, or with more than one of AF, PVC and BBB, are left out. Identical recordings are used once.
- `split.csv.gz` fixes the split. PTB-XL is split by patient. The other sources give no patient number in the files used, so they are split by recording.
- An earlier version of the model had been scored on a first test set, and those scores guided the present design. A new
  test set was therefore drawn from the earlier training recordings. It was not used for training or scoring during the
  redesign.

## How to run

A GPU is recommended. The reported run used a Tesla T4 in Google Colab. The first run also downloads and cleans the
recordings, which takes about 1.5 hours.

### Google Colab

1. Open `DQCGRC_Improved_Colab.ipynb` in [Colab](https://colab.research.google.com) (**File > Open notebook > GitHub**).
2. Choose **Runtime > Change runtime type > T4 GPU**.
3. Choose **Runtime > Run all** and allow Google Drive, where all work is saved.
4. The notebook starts with `MODE = "trial"`, a short check scored on the validation recordings. When it says ALL FINISHED, set
   `MODE = "full"` and choose **Run all** again. Only the full run gives the reported results.

### Your own computer

```bash
git clone https://github.com/drresearch2288/Fiaz_DQCGRC.git
cd Fiaz_DQCGRC
pip install -r requirements.txt
python run_all.py --mode trial --root ./work     # short check
python run_all.py --mode full  --root ./work     # reported experiment
python run_all.py --mode full  --root ./work --status     # progress
```

Results are written to `work/improved_trial/` and `work/improved_full/`.

### If the run stops

Run the same command, or the notebook, again. It continues from the last save point: training is saved after every
epoch, and finished models are kept. Do not change `config.py` during a run; the program stops if the settings differ.
Small differences from the reported numbers are possible with other hardware or library versions.

## Repository contents

| Path | Contents |
|---|---|
| `DQCGRC_Improved_Colab.ipynb` | Notebook for Google Colab |
| `run_all.py` | Main program |
| `config.py` | All settings |
| `split.csv.gz` | Fixed train/validation/test split |
| `dqcgrc/dataset.py`, `labels.py`, `signal_tools.py` | Download, label rule, signal cleaning and heartbeat detection |
| `dqcgrc/models.py` | DQCGRC network (encoder, graph, reservoir) and the CNN of the baselines |
| `dqcgrc/qaoa.py` | QAOA feature selection and the classical selectors |
| `dqcgrc/experiment.py` | Training, ablations, baselines and save points |
| `dqcgrc/scores.py`, `report.py`, `store.py` | Measures, tables and figures, safe saving |
| `docs/` | Architecture diagram (PNG and editable draw.io) |
| `results/tables/` | Result tables of the reported run (CSV) |
| `results/figures/` | Figures written by the program |
| `results/runs.zip` | Scores, confusion matrices and predictions of all 100 model runs |
| `results/config_used.json`, `results/log.txt` | Settings and log of the reported run |

The file numbers of the tables and figures are the program's own and differ from the numbering in the paper. The p values in
`paired_differences.csv` are not corrected for multiple comparisons.

Commits before this version hold an earlier prototype. Its outputs are not results of this study.

## Limits

- Only four classes and single-label recordings are covered, so the results do not describe unselected clinical data.
- The Task 2 test set has only 19 PVC recordings.
- The settings of DQCGRC were chosen on development data, and the baselines were not tuned separately.
- The model keeps 500 training recordings in memory, as Experience Replay does.
- This is research code, not a medical device. Do not use it for diagnosis.
