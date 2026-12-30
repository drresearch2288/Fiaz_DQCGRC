# DQCGRC, improved version: real experiment on public ECG data

This program trains the improved DQCGRC and the comparison models and writes the tables and figures.
No result is typed in or generated at random.

## How to run it in Google Colab

1. Unzip this folder on your computer. Go to https://colab.research.google.com, choose
   **File > Upload notebook** and pick `DQCGRC_Improved_Colab.ipynb`.
2. Choose **Runtime > Change runtime type > T4 GPU**.
3. Choose **Runtime > Run all**. Allow Google Drive (the same account as before), and pick
   `DQCGRC_Improved_Colab.zip` when asked.
4. Leave `MODE = "trial"` for the first run. When it says ALL FINISHED, change it to
   `MODE = "full"` and choose **Run all** again.
5. Send back `DQCGRC_improved_results_full.zip` from the `DQCGRC` folder in your Drive.

**Keep the folder `DQCGRC/full` of the first run in your Drive.** Its ECG records are used again, so nothing is
downloaded. If it was deleted, the program downloads the records again (about 1.5 hours).
You need about 2 GB free on Google Drive. The results of the first run are not changed; the new ones go into `DQCGRC/improved_full`.

## If Colab stops

Open the notebook and choose **Run all** again. Nothing needs to be deleted or changed.

| Part | Saved after | Lost at most |
|---|---|---|
| Heartbeat positions | once | about 2 minutes |
| Neural network training | every epoch | one epoch |
| Each network after each dataset | at once | nothing |
| QAOA and read-out | every dataset of every model | one step |
| Finished models | at once | nothing |

Do not change `config.py` in the middle of a run; the program stops if the settings differ.

## What was changed in the model

| Part | First version | Improved version |
|---|---|---|
| Beat description | fixed wavelet values | learned from the signal by a small convolutional network |
| Beat graph | linked beats of different patients | links each beat to the similar beats of the same record, and sees how it differs from them |
| Reservoir | replaced the graph features, one slow leak (0.1) | added beside the graph features, four leaks (0.2 to 1.0) |
| 128 features | random projection | learned |
| QAOA | 2 layers, penalty for wrong counts | 3 layers, ring XY mixer: every measurement is a valid choice of 4 out of 16 |
| Classifier | one forest per dataset, averaged | one closed-form ridge read-out that gives the network's class scores from the 32 chosen features |
| Learning new datasets | network frozen after Task 1 | network goes on learning with a memory of 500 records and its own earlier answers for them |
| Rare classes (PVC) | full inverse weights | square-root weights |

The paper must now say that 500 training records are kept, as Experience Replay does.

## Fair comparison

- Every model has the same training records, signal changes, number of epochs, learning rates and class weights.
- Experience Replay and DER++ have the same memory of 500 records.
- All ablations and baselines are reported, including any that do better than DQCGRC.

## Test records

The results of the first run on its test records had been seen when this version was designed. They are therefore not
used for testing again. `split.csv.gz` fixes a new test set: 15% of the records of each dataset and class, taken only
from the first run's **training** records, by patient where patients are known. The first run's test records are now
training records. The new test records were not used for training or scoring while the improved version was being designed; design
choices were made on the first run's test records. Two limits to state in the paper: the first version was trained on the new test
records, so its old numbers and the new ones come from different test sets; and only PTB-XL gives patient numbers, so the
other sources are split by record.

The trial is scored on the validation records, never on the test records.

## Output (in `DQCGRC/improved_full/` on your Drive)

- `results/table2_datasets.csv`: records used per class and part
- `results/table3_complexity.csv`: size, time and speed, measured on your GPU
- `results/table4_5_all_models.csv`: all models, mean ± SD over 5 seeds
- `results/paired_differences.csv`: the improved model against each other model, seed by seed (paired t test, not
  corrected for the number of comparisons; five seeds are few)
- `results/accuracy_after_each_task.csv`, `every_seed.csv`: the details
- `results/qaoa_summary.csv`, `qaoa_every_block.csv`: warm against cold start, and QAOA against random choice
- `figures/`: Figures 2 to 12 at 300 dpi
- `runs/`: every model's scores, confusion matrices and predictions

The quantum circuits are simulated on an ordinary computer. At 16 qubits with 4 chosen features there are only 1,820
choices, so the exact answer is known and no quantum speed-up can be claimed.

## Check made before the full run

On the first run's test records (used only for design), with two repeats and this recipe: DQCGRC accuracy 0.956,
macro F1 0.928, PVC recall 0.854, BWT -0.003; Experience Replay 0.951, 0.922, 0.857, -0.013. The first DQCGRC had
0.897, 0.801, 0.391, -0.001 on the same records. These are development numbers, not results for the paper.

## Files

`config.py` settings, `run_all.py` main program, `split.csv.gz` fixed split, `dqcgrc/dataset.py` records,
`labels.py` label rule, `signal_tools.py` beats, `models.py` beat graph, reservoir and CNN, `qaoa.py` feature selection,
`experiment.py` training and save points, `scores.py` measures, `report.py` tables and figures, `store.py` safe saving.
