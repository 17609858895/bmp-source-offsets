# Source offsets in machine learning models for biochemical methane potential

Code and result tables for the manuscript *Source offsets limit the transfer of machine learning models for biochemical methane potential*.

The analysis asks why models trained on published biochemical methane potential (BMP) data lose accuracy for a new source and how much of the loss can be recovered with a few in-house measurements. It covers 21 learners compared in a random split and on unseen sources, the size of the systematic offset of each source, relationships within and between sources, the effect of pretreatment, the correction with in-house references and tests with two inter-laboratory studies, which also show how much of the offset can be due to differences between laboratories.

## Data

The input data are not included here. Download them from the original publishers and place them as follows.

| Data | Source | Location |
|---|---|---|
| Compiled BMP records (1,128 records, 59 sources; version 2, CC BY 4.0) | Duarte et al., Mendeley Data, https://doi.org/10.17632/g6z68g9ytb.2 | `data/duarte2026/dataset_v1_theoretical.csv` |
| First inter-laboratory study (37 laboratories, common protocol, five substrates) | Hafner et al., https://github.com/sashahafner/BMP-data (`data/BMP.csv`, `data/tests.csv`), described in https://doi.org/10.3390/w12061752 | `data/hafner/BMP-data/data/` |
| Second inter-laboratory study (31 laboratories, own procedures, six substrates) | Hafner et al. (2026), https://github.com/AU-BCE-EE/Hafner-2026-IL-BMP (`data/BMP_rep.csv`, `BMP_calc.csv`, `setup.csv`, `SMP.csv`), CC BY 4.0 | `data/hafner2026/data/` |

Please cite the original publications when you use these data.

## Contents

- `scripts/bmp_common.py`: data preparation, learners and cross-validation helpers
- `scripts/01_…` to `scripts/28_…`: analyses, numbered in the order in which they are run
- `scripts/25_supplementary_tables.py`: assembles the supplementary tables
- `scripts/make_fig*.py`, `scripts/generate_paper_figures.py`: figures (`scripts/fig_main.py`: layout of the main figures, drawn at the printed width of 146 mm)
- `results/`: output of the analyses (predictions, metrics, intervals). In the files `28_*`, "Test 1" and "Test 2" are the first and second round of the second inter-laboratory study
- `tables/`: Tables S1–S23 as CSV files and as one workbook

| Question | Scripts | Figures |
|---|---|---|
| Do the records reveal their source? | 06, 14 | 1 |
| How accurate are the learners on unseen sources? | 01, 07, 13, 16, 26 | 2, S1, S2 |
| How large is the source offset and what explains it? | 15, 19, 21, 26, 27, 28 | 3, 7b, S3, S4 |
| Which relationships hold within and between sources? | 08, 12, 27 | 4 |
| What is the effect of pretreatment? | 04, 18, 26 | 5 |
| Do in-house references correct the offset? | 11, 17, 17b, 23, 23b, 27 | 6, S5–S7 |
| Do the corrections work in inter-laboratory studies? | 21, 22, 26, 27, 28 | 7, S8 |

## Running the code

```bash
pip install -r requirements.txt
python scripts/15_study_offsets.py            # one analysis
python scripts/25_supplementary_tables.py     # tables
python scripts/generate_paper_figures.py      # figures
```

The results that later scripts need are included in `results/`, so that each script can be run on its own. Most scripts take less than five minutes on eight cores. The comparison of the learners (01), the stacked model (07), the nested test of the corrections (23) and the removal of groups of variables (27, part `ablation`) take longer.

## Licence

The code is released under the MIT licence. The result tables are released under CC BY 4.0.
