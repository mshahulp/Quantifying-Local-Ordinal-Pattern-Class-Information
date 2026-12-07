# Temporal-order information of the UCR archive (code and results)

Code for "Quantifying Local Ordinal-Pattern Class Information: An Information-Theoretic Audit of the UCR Time Series Archive".

## Contents
- `code/ordinfo.py` core measure (ordinal patterns, three entropy estimators, surrogate and label-permutation tests)
- `code/run_ucr.py` scores for the UCR archive (`--split all --ties random --B 200 --d 4 --tau 1 4 8 16`)
- `code/run_classifiers.py` classifier arm (1-NN, Random Forest, MiniRocket, Catch22, `qfeat` quantile-feature baseline; conditions original, fixperm, indep, sorted; `--dedup` removes test series that equal a training series)
- `code/review_runs.py` tie-seed stability, whole-series bootstrap CI, 999 label permutations on real data
- `code/review_synth.py`, `code/review_dilution.py`, `code/amplitude_test.py`, `code/synthetic.py` synthetic experiments (all seeds are in the code)
- `code/check_duplicates.py` exact train/test duplicates
- `code/make_all_figures_svg.py` all seven manuscript figures as SVG (`python code/make_all_figures_svg.py --data results --out figures`); `code/make_figures.py`, `code/make_figures2.py` are the PNG versions it was built from
- `results/` per-dataset score tables (long.csv: all settings with surrogate means, label-permutation statistics and p-values), classifier accuracies (clf_all.csv), accuracy drops, synthetic results

## Seeds
Dataset seed = CRC32(dataset name) mod 2^31 (tie-breaking, shuffles, permutations). Classifier seeds 0-4 (seed 0 = original split). Synthetic scripts use numpy `default_rng` with the seeds written in each script.

## Software
Python 3, numpy 2.5.3, scipy, pandas, scikit-learn 1.9.1, sktime 1.3.0, numba 0.68.1, matplotlib. Tests: `pytest`.

## Data
UCR archive (2018): https://www.cs.ucr.edu/~eamonn/time_series_data_2018/ (not redistributed here).

## Licence and citation
Code: MIT (see `LICENSE`). Result tables in `results/`: CC BY 4.0. See `CITATION.cff`. Archived version with DOI: [Zenodo DOI to add].

## Notes
- Scripts expect the UCR archive in `data/ucr` and write to `results/`. `amplitude_test.py` writes to `fig/` (create the folder first).
- Running the full pipeline takes many hours; the CSV files in `results/` are the outputs the manuscript uses, so figures can be rebuilt without rerunning anything.
