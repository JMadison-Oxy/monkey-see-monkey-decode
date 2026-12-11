# Monkey See, Monkey Decode

**A simple model of shared face codes across macaque brains**
James Madison · Occidental College · Computer Science Senior Comprehensive Project, Fall 2026

Studies of the macaque face-patch system often pool neurons from several
animals, which assumes that different monkeys encode faces the same way. This
project tests that assumption. Using public single-neuron recordings from the
anterior medial (AM) face patch of two macaques (134 and 59 neurons) viewing
the same 200 face images (Freiwald & Tsao, 2010), each monkey's population
response is turned into a representational dissimilarity matrix (RDM): a
200×200 description of which faces the population treats as similar. Because
both RDMs share one stimulus space, a support vector machine (SVM) trained on
one monkey can be tested on the other with no retraining.

| Result | Bert→Lupo | Lupo→Bert | Chance |
|---|---|---|---|
| Identity (25-way), original transfer | 66.5% | 70.5% | 4.0% |
| Identity, strict (leakage-free) transfer | 50.9% | 57.1% | 4.0% |
| Orientation (7-way), original transfer | 62.9% | 70.9% | 14.3% |
| Orientation, strict transfer | 51.4% | 57.7% | 14.3% |

All transfer results are significant (p < 0.001, 1,000-shuffle permutation
tests). The "strict" numbers are the ones worthy of trust: the original 
features contain a positional shortcut, which `strict_transfer.py` removes.

---

## Part 1: How to run the code

### Requirements

- **Python 3.13** (the version the results were generated with). Other recent
  versions of Python 3 will likely work, but the pinned package versions in
  `requirements.txt` are only guaranteed to install on 3.13.
- **Packages:** `numpy`, `scipy`, `scikit-learn`, `matplotlib`, pinned to exact
  versions in `requirements.txt`.
- **Hardware:** any laptop. No GPU. About 400 MB of free disk space for the
  data; peak memory use is under 200 MB.
- **Operating system:** macOS, Linux, or Windows. The commands below are for
  macOS/Linux; on Windows, use `python` instead of `python3`, activate the
  environment with `.venv\Scripts\activate`, and run the scripts one at a time
  instead of using `run_all.sh`.
- **Time:** the whole pipeline takes about 3 minutes on a 2-core machine.

### 1. Get the code and install the packages

```bash
git clone https://github.com/<username>/monkey-see-monkey-decode.git
cd monkey-see-monkey-decode
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Get the data

The recordings are not included in this repository. Download the
**Freiwald–Tsao Face Views AM dataset in raster (CSV) format** from the Neural
Decoding Toolbox website and put the 193 CSV files in
`data/Freiwald_Tsao_faceviews_AM_data_csv/`. Step-by-step instructions and a
description of the file format are in [`data/README.md`](data/README.md).

### 3. Run everything

```bash
./run_all.sh
```

If your data is somewhere else, pass the folder: `./run_all.sh /path/to/Freiwald_Tsao_faceviews_AM_data_csv`.

This runs each analysis in order and writes every result and figure to
`results/`. To run one stage at a time:

| Step | Command | Time | Output |
|---|---|---|---|
| Load data | `python3 load_data.py --data <folder>` | 10 s | `results/pop_cross.npz`, `results/pop_within.npz` (caches) |
| Stage 1: within-monkey decoding | `python3 within_monkey.py --data <folder>` | 2 s | `results/within_monkey_results.json` |
| Stage 3: cross-monkey transfer | `python3 cross_monkey_svm.py --data <folder>` | 25 s | `results/cross_monkey_results.json` |
| Stage 4: strict transfer and controls | `python3 strict_transfer.py --data <folder>` | 30 s | `results/strict_transfer_results.json` |
| Stage 5: neuron dropping (original) | `python3 neuron_dropping.py --data <folder> --mode original` | 30 s | `results/neuron_dropping_original.json` |
| Stage 5: neuron dropping (strict) | `python3 neuron_dropping.py --data <folder> --mode strict` | 60 s | `results/neuron_dropping_strict.json` |
| Figures | `python3 make_figures.py --data <folder>` | 1 s | `results/fig_rdms.pdf`, `fig_transfer.pdf`, `fig_dropping.pdf` |

Every script accepts `--data <folder>` (where the CSVs are) and `--out <folder>`
(where results go, default `results/`). The stages can be run in any order
after `load_data.py`, except that `make_figures.py` needs the JSON files from
Stages 3–5.

### Reproducing the paper's numbers

The JSON files already in `results/` are the exact outputs used in the paper.
After running the pipeline, your files should match them. All random seeds are
fixed, so every number reproduces to the decimal. **fingers crossed**

Where to find each result:

| Paper result | File | Key |
|---|---|---|
| Within-monkey SVM and MLP accuracy | `within_monkey_results.json` | `*_am.leave_one_orientation_out`, `*_am.view_generalization` |
| Original transfer, permutation p-values | `cross_monkey_results.json` | `bert_to_lupo`, `lupo_to_bert` |
| Bert–Lupo RDM correlation (ρ = 0.30) | `cross_monkey_results.json` | `rdm_correlation` |
| Bert at 59 neurons (original) | `cross_monkey_results.json` | `bootstrap_59` |
| Strict transfer and within-monkey ceilings | `strict_transfer_results.json` | `strict` |
| Strict permutation tests | `strict_transfer_results.json` | `permutation` |
| Bert at 59 neurons (strict) | `strict_transfer_results.json` | `bootstrap_59` |
| Shortcut controls (scramble null, diagonal masking) | `strict_transfer_results.json` | `controls` |
| Neuron-dropping curves | `neuron_dropping_original.json`, `neuron_dropping_strict.json` | `curve.<n>` |

One known exception: neuron-dropping points with only one or two neurons can
differ slightly across library versions, because the correlation distance is
undefined for a single neuron. Those points are at chance either way.

---

## Part 2: How the code is organized

![Data flow through the repository](docs/dataflow.png)

The code is a small shared library (`load_data.py`, `rdm.py`) plus one script
per analysis stage. Each stage reads the same cached population matrices,
does one job, and writes one JSON file. `make_figures.py` only reads JSON, so
figures can be restyled without rerunning any analysis.

### Components

| File | What it does | Reads | Writes |
|---|---|---|---|
| `load_data.py` | Parses the 193 CSVs. For each neuron and image, sums spikes in the 100–400 ms response window and averages over trials. | raw CSVs | `pop_cross.npz`, `pop_within.npz` |
| `rdm.py` | `build_rdm(pop)`: z-scores each neuron across images, then computes 1 − Pearson r between every pair of image responses. | a population matrix | a 200×200 RDM (in memory) |
| `within_monkey.py` | Stage 1. SVM vs. MLP identity decoding inside each monkey, testing on head orientations not seen in training. | `pop_within.npz` | `within_monkey_results.json` |
| `cross_monkey_svm.py` | Stage 3. Trains an SVM on one monkey's RDM rows and tests it on the other's; permutation tests; Bert–Lupo RDM correlation; Bert subsampled to 59 neurons. | `pop_cross.npz` | `cross_monkey_results.json` |
| `strict_transfer.py` | Stage 4. Leakage-free transfer (held-out views or identities, with their RDM columns removed), within-monkey ceilings, and the controls that measure the shortcut. | `pop_cross.npz` | `strict_transfer_results.json` |
| `neuron_dropping.py` | Stage 5. Transfer accuracy as Bert's population shrinks from 134 to 1 neuron (`--mode original` or `--mode strict`). | `pop_cross.npz` | `neuron_dropping_<mode>.json` |
| `make_figures.py` | Draws the paper's Figures 2–4. | JSON files, `pop_cross.npz` | `fig_*.pdf`, `fig_*.png` |
| `run_all.sh` | Runs everything in order. | | |

### Data passed between components

- **Population caches** (`results/pop_cross.npz`, `results/pop_within.npz`): NumPy archives with
  - `bert` (200 × 134) and `lupo` (200 × 59): mean spike count per trial for each image (row, image IDs 1–200 in order) and neuron (column);
  - `person` (200,): identity 1–25; `orient` (200,): head orientation as a string;
  - `bert_ntrials`, `lupo_ntrials`: trials per image and neuron; `bert_sites`, `lupo_sites`: neuron names in column order.
  The two caches differ only in the response window: `cross` uses 301 one-millisecond bins (100–400 ms inclusive) and `within` uses 300 (100–399 ms). That one-bin difference comes from the draft/test/working process scripts and was kept so every number reproduces exactly. As far as I can tell, it doesn't affect anything. It's been a journey!
- **RDMs**: 200 × 200 NumPy arrays, built on the fly by `rdm.build_rdm` (fast, they are not cached). Rows and columns are in image-ID order, images are grouped into 8 blocks of 25 by head orientation.
- **Result files**: JSON. Accuracies are fractions (0.665 = 66.5%). Each analysis records its accuracy, permutation p-value and null-distribution summary (`null_mean`, `null_max`), or bootstrap mean, standard deviation and 95% interval (`mean`, `sd`, `ci95`).

### Design decisions

- **Why RDMs?** The two monkeys have different numbers of neurons and no neuron corresponds to any other, so a classifier trained on one can't take the other's raw responses. [Whomp Whomp] An RDM is indexed by image, not by neuron, so it has the same shape and meaning for both animals. Alternatives (PCA, regression, hyperalignment) either don't make the axes correspond or need data from both monkeys during training.
- **Why a separate strict test?** Both monkeys saw the same 200 images, and every RDM row has a 0 at its own image's column. That lets a classifier recognize *which* image it's looking at instead of using shared geometry. `strict_transfer.py` removes the test images and their columns from training. The original analysis is kept, unchanged, in `cross_monkey_svm.py` so the two can be compared.
- **Why cache the population matrices?** Parsing 340 MB of CSV takes about 10 seconds; every later stage starts from the same matrices in under a second.
- **Why one script per stage?** Each stage answers one question and can be rerun or changed alone. The shared loading and RDM code lives in one place, so a change there reaches every analysis.
- **Why fixed seeds?** Several analyses involve random draws (permutation tests, subsampling neurons). The seeds, and the order of the draws, match the analyses behind the paper, so results reproduce exactly instead of approximately.

### How to extend it

- **Different classifier:** each stage builds its SVM in one small function (`make_svm` in `within_monkey.py`, `make_svm` in `cross_monkey_svm.py`, `Task._fit_predict` and `svm_acc` in `strict_transfer.py`, `make_svm` in `neuron_dropping.py`). Swap in any scikit-learn classifier there.
- **Different distance measure:** change the `metric` in `rdm.build_rdm` (for example `"euclidean"` or `"cosine"`); all RDM-based stages pick it up.
- **Different response window:** add an entry to `WINDOWS` in `load_data.py` and pass its name as `window=`.
- **Other face patches (ML/MF, AL):** the same lab distributes face–object–body recordings from those patches. Point `load_data._load_monkey` at the new files by changing the file pattern `raster_data_{monkey}_am_site*.csv`.
- **More animals:** add names to `MONKEYS` in `load_data.py`. The transfer code works for any pair of animals that saw the same images.

---

## Project history

This project started as a Fungal Computer Interface: an attempt to classify
environmental stimuli from the electrical signals of oyster-mushroom mycelium.
When the fungal recordings did not produce a usable dataset in time, the project
moved to this primate dataset, which poses the same computational problem of 
labeling a stimulus from a biological signal. The SVM-versus-MLP comparison in 
`within_monkey.py` comes from that first plan. On this dataset the MLP stayed 
near chance, so later stages use only the SVM, and the comparison is kept as a 
vestigial record of that step.

## Data credit

Freiwald, W. A., & Tsao, D. Y. (2010). Functional compartmentalization and
viewpoint generalization within the macaque face-processing system.
*Science*, 330(6005), 845–851. https://doi.org/10.1126/science.1194908

Meyers, E. M., Borzello, M., Freiwald, W. A., & Tsao, D. (2015). Intelligent
information loss: The coding of facial identity, head pose, and non-face
information in the macaque face patch system. *Journal of Neuroscience*,
35(18), 7069–7081.

## AI assistance

This code was written with the help of Claude (Anthropic), an AI assistant. Claude helped write, refactor and debug the scripts, and check that a fresh run reproduces every number in the paper. All design decisions and results were reviewed by the author.

## License

Code: MIT (see `LICENSE`). The dataset is not covered by this license and is
not redistributed here.
