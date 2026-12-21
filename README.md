# winners-curse-insurance

Code for the preprint [Contreras (2026)](#references), *A Simple Model of the Winner's Curse in Competitive Insurance
Pricing* ([SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7799578)).

The code is designed for experiments that train many models side by side, rather than for carefully tuning a single
model. I would be glad if you want to reuse it.

The repository also reproduces the tables and empirical figures of the main text, with step-by-step instructions:
model training on five-fold rotations of freMTPL2 and of the Espinosa et al. multi-coverage motor portfolio, pairwise
and simultaneous competition between the fitted models, and the LaTeX tables and PDF figures.

Run every command from the repository root. The environment is managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
```

`pyproject.toml` requires Python 3.12 and `uv.lock` pins every package, so that the runs of the paper are reproduced
exactly. To reuse the package rather than reproduce the paper, you can drop the `<3.13` bound from `requires-python`,
delete `uv.lock` and run `uv sync`.

The code was developed with the help of Claude Code and GitHub Copilot.

## Reproducing main text tables and figures
### 1. Data

**freMTPL2** (CASdatasets, Dutang and Charpentier, 2026), with R:

```bash
Rscript data_preparation/download_freMTPL2.R
```

**Espinosa et al. (2026)**: download the zip of *A detailed dataset of motor insurance policies with coverage-specific
financial information* (Mendeley Data, [doi:10.17632/sw4jmdb2sm.1](https://doi.org/10.17632/sw4jmdb2sm.1))
and put the zip in `data/01_raw/espinosa/` (the notebook reads it without unzipping).

Then build the catalogs by running the two notebooks in `data_preparation/`:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace data_preparation/prepare_freMTPL2.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace data_preparation/prepare_espinosa.ipynb
```

- `prepare_freMTPL2.ipynb` → `data/02_catalogs/freMTPL2_paper/`
- `prepare_espinosa.ipynb` → `data/02_catalogs/espinosa_paper_kfold5/` (insureds split in five folds)

The steps the two notebooks share (column names, split draws, writing and validating a catalog) are in
`riskcompare.prepare`.

### 2. Train the models

```bash
uv run python paper/01_train_models/train_kfold5.py freMTPL2_paper_kfold5_cap995.yml freMTPL2_kfold5_cap995
uv run python paper/01_train_models/train_kfold5.py espinosa_paper_kfold5_cap995.yml espinosa_kfold5_cap995
```

The script fits every model of a configuration in `paper/00_configuration/` on the five rotations (`--fold k` runs
one), then builds the frequency × severity compositions and their isotonic recalibrations. Fits go to
`artifacts/`; the resolved configuration of each rotation goes to `results/<experiment>/fold_k/`. Completed fits
are reused when the script is run again.

### 3. Competition

```bash
uv run jupyter nbconvert --to notebook --execute --inplace paper/02_competition/analyze_freMTPL2.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace paper/02_competition/analyze_espinosa.ipynb
```

The two notebooks (also runnable from Jupyter) evaluate the competition on the held-out folds with test claims
capped at the 99.5% weighted quantile of the training claims, and write CSV tables to
`results/<experiment>/tables/`. The competition is played by
`pricearena.Arena`, on the test policies of one fold with every prediction scaled to the test mean: the quality of
each model (`quality`), the pairwise matches with their Ginis, ranking overlaps and Gini approximation (`play`,
`play_all`) and the simultaneous market (`play_market`). Each notebook plays the matches first, then keeps the rows
and columns of the published tables under their labels, with previews of the tables (and of the Espinosa elasticity
curves). `--inplace` saves the outputs in the notebooks.

To explore other matches, read the experiment once and pick models from its table:

```python
import riskcompare as rc
from pricearena import Arena

experiment = rc.Experiment("freMTPL2_paper_kfold5_cap995.yml", "freMTPL2_kfold5_cap995")
models = experiment.models.filter(coverage="total", recalibrated=True, training_set="fold_0")
direct, composed = models.filter(form="direct").names, models.filter(form="composed").names

catalog = experiment.catalog("fold_0")
arena = Arena(
    catalog, training_set="fold_0", coverage="total", caps=catalog.target_caps("fold_0", 0.995),
    loading=1, logit_slope=6, scale_to_target_mean=True,
)
arena.play(direct, composed).by_match()  # every direct model against every composed one
```

`experiment.models.table` lists every model with its `algorithm`, `task`, `form` (`direct` or `composed`),
`recalibrated`, `coverage`, `training_set` and whether its run is `completed`.

### 4. Tables and figures

```bash
uv run jupyter nbconvert --to notebook --execute --inplace paper/03_main_text/build_main_tables.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace paper/03_main_text/espinosa_elasticity.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace paper/03_main_text/formula_accuracy.ipynb
```

`build_main_tables.ipynb` writes to `tables/`:

| File | Main-text table |
|---|---|
| `freMTPL2_gini_summary.tex` | Claims Ginis, claims-to-self ratios and ranking overlaps (freMTPL2) |
| `freMTPL2_selection.tex` | Pairwise and simultaneous competition (freMTPL2) |
| `espinosa_main_selection.tex` | Won-book loss ratios, Ginis and overlaps by coverage (Espinosa) |

The two figure notebooks write to `figures/`:

| File | Main-text figure |
|---|---|
| `espinosa_pairwise_selection_elasticity_kfold.pdf` | Won-book loss ratios against price sensitivity by coverage (Espinosa) |
| `full_formula_won.pdf` | Observed against full-formula won-book selection factors (both datasets) |

## Layout

```text
data_preparation/            download of freMTPL2 and Espinosa et al., raw data → prepared catalogs
src/riskcompare/             configuration, prepared-data catalogs, preprocessing, training and catalog of fitted models
src/pricearena/              pairwise and market competition between models, with their KPIs (Arena)
paper/                       reproduction of the tables and figures of the paper
  00_configuration/          model, preprocessing and fold definitions (YAML)
  01_train_models/           five-fold training
  02_competition/            competition on the held-out folds
  03_main_text/              LaTeX tables and empirical figures of the main text
```

## References

- Contreras, D. A. (2026). A Simple Model of the Winner's Curse in Competitive Insurance Pricing. SSRN preprint
  (8 December 2026). Available at <https://ssrn.com/abstract=7799578> or
  [doi:10.2139/ssrn.7799578](https://dx.doi.org/10.2139/ssrn.7799578).
- Dutang, C. and Charpentier, A. (2026). *CASdatasets: Insurance datasets*. R package version 1.2-1.
  [doi:10.57745/P0KHAG](https://doi.org/10.57745/P0KHAG). Source of freMTPL2.
- Espinosa, P., Lledó, J. and Atance, D. (2026). A detailed dataset of motor insurance policies with
  coverage-specific financial information. *Data in Brief*, 112883. Data on Mendeley Data,
  [doi:10.17632/sw4jmdb2sm.1](https://doi.org/10.17632/sw4jmdb2sm.1).
- Astral. *uv: an extremely fast Python package and project manager*. <https://github.com/astral-sh/uv>.
