# ASRT-Net for VEED

ASRT-Net training and evaluation for binary happiness–sadness classification on the VEED EEG dataset. The VEED recordings, acquisition files, cohort definitions, and trained weights are private. Supply authorized local data to run the pipeline.

## Train from features

Use Python 3.9–3.12. Install dependencies and run leave-one-subject-out (LOSO) evaluation.

```sh
python -m pip install -r requirements.txt
python train_veed.py --data data/features --output runs/veed
```

The feature directory contains one `sub-*.npz` per participant. Each file contains normalized DE-LDS features `x` shaped `(N, 21, 62, 5)` and window labels `y` shaped `(N,)`, with happiness coded 0 and sadness coded 1. Use the 20 participants from the study to run its full 20-fold design.

## Generate features from cleaned EEG

```sh
python -m preprocessing.veed --source data/cleaned --output data/features --subjects sub-demo01 sub-demo02
```

Replace the demo names with your complete participant list. For each participant, place one cleaned 250 Hz BrainVision recording in each of `ses-12/eeg` (happiness) and `ses-06/eeg` (sadness), under `data/cleaned/<participant>/`. Keep the header, EEG binary, marker file, and same-stem `_validity.npz` together. The mask must contain `valid_samples`, one Boolean for each sample. Feature extraction uses only valid windows in the 62-channel order in `preprocessing/features.py`.

## Start from raw BrainVision EEG

Install the additional dependencies and repeat the following commands for each continuous acquisition block. Use a separate work directory for each block.

```sh
python -m pip install -r requirements-raw.txt
python -m preprocessing.veed_align --manifest data/block.json --output work/block
python -m preprocessing.veed_clean --job work/block/job.json --mapping work/block/mapping.json --cap data/cap.dpa --work work/block/ica --output data/cleaned
```

Each manifest describes a continuous BrainVision recording and the trial excerpts present in that block. Use relative paths from the manifest directory, or absolute paths. Replace the demo values with acquisition-specific values. Include the corresponding `sadness` trial with session `06` in the manifest for the block in which it occurs.

```json
{
  "subject": "sub-demo01",
  "part": 1,
  "source_header": "raw/continuous.vhdr",
  "trials": [
    {
      "task": "happiness",
      "session": "12",
      "cut_header": "raw/happiness.vhdr",
      "approx_start_s": 120
    }
  ]
}
```

Cleaning uses the acquisition cap's CURRY coordinate file. For any manually confirmed bad channels, repeat `--bad-channel CHANNEL` when running the cleaning command. Once both trials for each participant are exported, generate the feature files and run training using the commands above.

## License

See [LICENSE-CBCR](LICENSE-CBCR) for the noncommercial terms that apply to the bundled third-party code.

The VEED data are available upon request from Professor Yu at <siyi_yu@cdutcm.edu.cn>.
