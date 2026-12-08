# DMoE manuscript analysis code

Python analysis code for *DMoE: A Dual-Head Mixture-of-Experts Model for Multivalent Influenza Vaccine Immunogenicity Prediction*. DMoE predicts post-vaccination hemagglutination inhibition (HAI) titers and seroconversion for H1N1, H3N2, and influenza B.

**Main model:** [`src/primary.py`](src/primary.py) contains the DMoE model definition, tree and neural network training, prediction fusion, and validation. Run it with `python run_analysis.py primary` and the arguments below.

## Repository files

- [`run_analysis.py`](run_analysis.py) runs the analysis selected on the command line.
- [`requirements.txt`](requirements.txt) lists Python dependencies and versions.
- [`src/ha_features.py`](src/ha_features.py) reads and validates the precomputed covariates used by the model.

## Analyses

| Command | Python script | Manuscript outputs |
| --- | --- | --- |
| `primary` | `src/primary.py` | Tables 1–2 and the Full DMoE values in Figures 5–10 |
| `baselines` | `src/baseline_comparators.py` | Lasso, Random Forest, and LightGBM values in Figures 5–6 |
| `standalone` | `src/standalone_comparators.py` | Standalone LightGBM and TabTransformer values in Figures 7–8 |
| `cross-strain` | `src/cross_strain_ablation.py` | Single-strain input values in Figures 9–10 |
| `shap` | `src/shap_analysis.py` | SHAP panels in Figure 11 and feature rankings in Table S5 |

The primary V131 run used 3,304 participants from the 2012 and 2014 trials for development and 1,084 participants from the 2015 control group for external testing. The archived baseline comparison in Figures 5–6 used 2,121 development and 514 external test participants under the reference-model complete-case filters. The standalone runs in Figures 7–8 used target-strain feature sets, labeled `single` in their source report. In Figures 9–10, the displayed Full values come from V131 and the displayed Single values come from the archived single-strain input run.

## Run an analysis

Use Python 3.11 in an isolated environment and install the dependencies from `requirements.txt`.

```sh
python -m pip install -r requirements.txt
python run_analysis.py --help
python run_analysis.py primary --data-dir ../approved-inputs --ha-features ../approved-inputs/ha_covariates.csv --output-dir ./outputs
python run_analysis.py baselines --data-dir ../approved-inputs --output-dir ./outputs
```

Run the commands from the repository root. For `standalone`, `cross-strain`, and `shap`, use the same arguments as `primary`. Each analysis writes to its own subdirectory in the selected output directory. Replace the example paths with local paths in an authorized analysis environment.

## Input requirements

- Point `--data-dir` to the authorized workbooks `2012.xlsx`, `2014.xlsx`, and `2015.xlsx`. The default worksheet is `免疫原性数据 (2)`. Use `--sheet` for an equivalent export with a different sheet name. The scripts expect the original study fields for sex, age, group, BMI, and paired HAI titers.
- For `primary`, `standalone`, `cross-strain`, and `shap`, point `--ha-features` to the precomputed covariate CSV for that analysis. The required columns are `year`, `Strain`, `Strain_Name`, `Seq_PC1`, `Seq_PC2`, and `Seq_PC3`. The table must have one row per trial year and strain. The `baselines` command uses the workbooks alone.

Reproducing the reported study runs requires the authorized workbooks and the corresponding precomputed covariates. Store participant-level files and outputs outside the repository.
