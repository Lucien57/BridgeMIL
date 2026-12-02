# Dataset preparation and prepared-data format

The dataset-specific scripts that read and segment the original EEG recordings are
outside this release. This document records the preparation choices and LMDB
input format. The training implementation starts from those prepared windows.

## Preparation protocol

| Dataset | Source | Classes (integer labels) | Channels | Signal preparation | Windows |
| --- | --- | --- | ---: | --- | --- |
| ADFTD | OpenNeuro `ds004504` | HC=0, AD=1, FTD=2 | 19 | Convert to µV; select the 19 channels below; 0.5–45 Hz bandpass; 200 Hz resampling | 1 s, no overlap; concatenate RS then PS for each subject |
| Mumtaz2017 | NEMAR `nm000114` | HC=0, MDD=1 | 19 | Select the 19 channels below; 0.3–75 Hz bandpass; 50 Hz notch; 200 Hz resampling | 1 s, no overlap; concatenate EC then EO for each subject |
| Rockhill2021 | OpenNeuro `ds002778` | HC=0, PD=1 | 32 | Convert to µV; select the 32 channels below; 0.5–40 Hz bandpass; 200 Hz resampling | 1 s, 50% overlap; HC and PD medication-ON recordings |

The original scripts used MNE for filtering, resampling, and fixed-length epoching.
All retained windows were stored as `float32` arrays with shape `(channels, 200)`.
No fold assignment or z-score normalization was stored. The training code computes
normalization statistics from the training subjects separately for each fold.

Channel order matters because each backbone receives the arrays directly:

- **ADFTD:** `Fp1, Fp2, F7, F3, Fz, F4, F8, T3, C3, Cz, C4, T4, T5, P3, Pz, P4, T6, O1, O2`.
- **Mumtaz2017:** `EEG Fp1-LE, EEG Fp2-LE, EEG F3-LE, EEG F4-LE, EEG C3-LE, EEG C4-LE, EEG P3-LE, EEG P4-LE, EEG O1-LE, EEG O2-LE, EEG F7-LE, EEG F8-LE, EEG T3-LE, EEG T4-LE, EEG T5-LE, EEG T6-LE, EEG Fz-LE, EEG Cz-LE, EEG Pz-LE`.
- **Rockhill2021:** `Fp1, AF3, F7, F3, FC1, FC5, T7, C3, CP1, CP5, P7, P3, Pz, PO3, O1, Oz, O2, PO4, P4, P8, CP6, CP2, C4, T8, FC6, FC2, F4, F8, AF4, Fp2, Fz, Cz`.

The current split implementation also depends on the subject order described
below. Report any differences in source files, excluded subjects, filtering,
epoch rejection, or subject order when comparing results.

## Prepared LMDB contract

`utils/load_data.py` accepts one LMDB directory per dataset. By default it opens
`./data/<dataset>/`; `--lmdb-path` selects an exact directory. The database uses
Python pickle, so load only LMDB files from a trusted source.

The LMDB must contain `b'__keys__'`, a pickled list of byte-string window keys.
Each listed key maps to a pickled dictionary with these fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `data` | `float32` array, shape `(channels, 200)` | One unnormalized EEG window in the channel order listed above |
| `label` | integer | Subject diagnosis, consistent across its windows |
| `subject` | integer | Contiguous, 1-based subject index |
| `epoch` (optional) | integer | Window index within the subject |
| `trial_order` (optional) | integer | Window order within the subject |

The reader uses `data`, `label`, and `subject`. It uses the order in `__keys__`
as the temporal order of windows within each subject; Stage 1 samples nearby
windows by position. It sorts subject indices before returning the arrays. The
other two fields make the format easier to inspect. An optional pickled
`b'__meta__'` dictionary may record dataset name, sample rate, and dimensions.

Every subject needs at least one window. All windows must have the same channel
count and time length. The expected channel counts are 19 for ADFTD and
Mumtaz2017 and 32 for Rockhill2021. At 200 Hz with 1-second windows, the time
length is 200.

### Subject order required by the published split code

The split code in `utils/util.py` uses positions in the returned subject list,
not labels, to define its stratification groups. Preserve these positions to
reproduce its folds:

- **ADFTD:** subjects 1–36, 37–65, and 66 onward form the three
  stratification groups in that order. Keep the same participant order used to
  prepare the study data; the split code does not infer these groups from labels.
- **Mumtaz2017:** subjects 1–30 are HC and 31 onward are MDD.
- **Rockhill2021:** 31 subjects are ordered by source subject number 1–33,
  excluding 15 and 27. The HC positions (1-based) are
  `1, 2, 4, 7, 8, 10, 17, 19, 20, 23, 24, 27, 28, 29, 30, 31`;
  all other positions are PD.

The subject indices stored in LMDB are **positions in these lists**, not
necessarily the original dataset's participant identifiers. Missing subjects
or a different order require an explicit update to the split code and should
be reported with the results.
