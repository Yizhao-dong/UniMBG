# UniMBG

## Setting

### Datasets

| Dataset | Task | Subjects | Description |
| --- | --- | ---: | --- |
| [ADNI](http://adni.loni.usc.edu/) | AD vs. NC | 205 | Alzheimer's disease vs. normal controls |
| [ADNI](http://adni.loni.usc.edu/) | AD vs. MCI | 191 | Alzheimer's disease vs. mild cognitive impairment |
| [ADNI](http://adni.loni.usc.edu/) | MCI vs. NC | 264 | Mild cognitive impairment vs. normal controls |
| [ABIDE](http://fcon_1000.projects.nitrc.org/indi/abide/) | ASD vs. NC | 95 | Autism spectrum disorder vs. normal controls |

### Data Format

Organize each cohort as shown below. Use the AAL atlas to define the regions of interest (ROIs).

```text
data/
├── ADNI/
│   ├── FC/           # Functional connectivity matrices (.mat or .npy)
│   ├── SC/           # Structural connectivity matrices (.mat or .npy)
│   ├── labels.csv    # Columns: subject_id,label
│   └── folds/
│       ├── AD_NC/    # fold_1.json through fold_10.json
│       ├── AD_MCI/
│       └── MCI_NC/
└── ABIDE/
    ├── FC/
    ├── SC/
    ├── labels.csv
    └── folds/
        └── ASD_NC/   # fold_1.json through fold_10.json
```

Use matching subject IDs for FC filenames, SC filenames, and `labels.csv`. Both matrices must use the same ROI order.

- **Functional connectivity (FC)** uses Pearson correlations between ROI time series from fMRI data preprocessed with [DPARSF](http://rfmri.org/DPARSF).
- **Structural connectivity (SC)** uses fiber counts between ROIs from DTI tractography processed with [PANDA](https://www.nitrc.org/projects/panda/).

### 5-Fold Cross-Validation

We performed **10 repeats of 5-fold cross-validation (10 × 5 CV)** using [`run_cv.py`](run_cv.py) with the default settings `--repeats 10 --folds 5`.

Each task directory contains `fold_1.json` through `fold_10.json`. Each file holds all five train/test splits for one repeat. For example, `--path data/ADNI --data AD_NC` loads the files from `data/ADNI/folds/AD_NC/`.
