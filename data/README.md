# Data

This repository does not include the recordings or the face images. They were
collected by Freiwald & Tsao (2010) and are distributed by the Neural Decoding
Toolbox, not by this project.

## Download

1. Go to the Freiwald–Tsao Face Views AM dataset page on the Neural Decoding
   Toolbox website: <https://readout.info/downloads/datasets/freiwald-tsao-face-views-am-dataset/>
2. Download the dataset in **raster (CSV) format**.
3. Put the 193 CSV files in this folder so the layout is:

```
data/
└── Freiwald_Tsao_faceviews_AM_data_csv/
    ├── raster_data_bert_am_site013.csv
    ├── ...                              (134 files for Bert)
    ├── raster_data_lupo_am_site005.csv
    └── ...                              (59 files for Lupo)
```

About 340 MB in total. If you keep the files somewhere else, pass that folder
to any script with `--data <path>` (or as the argument to `run_all.sh`).

## File format

Each CSV holds one neuron ("site"). Each row is one trial (one presentation of
one image):

| Column(s) | Meaning |
|---|---|
| `site_info.monkey` | `bert` or `lupo` |
| `site_info.region` | `am` (anterior medial face patch) |
| `labels.stimID` | image number, 1–200 |
| `labels.person` | identity, 1–25 |
| `labels.orientation` | one of 8 head orientations (`front`, `left 3/4`, `left profile`, `right 3/4`, `right profile`, `up`, `down`, `back`) |
| `labels.orient_person_combo` | combined label (not used) |
| `time.1_2` … `time.800_801` | 800 one-millisecond bins; 1 = spike, 0 = none. Bin 1 starts at image onset. |

Images were shown for 200 ms with 200 ms gaps. Each image was shown a median of
4 times per neuron for Bert and 5 for Lupo. Six neurons are missing between one
and five images; `load_data.py` fills those entries with 0.

## Citation

Freiwald, W. A., & Tsao, D. Y. (2010). Functional compartmentalization and
viewpoint generalization within the macaque face-processing system. *Science*,
330(6005), 845–851. https://doi.org/10.1126/science.1194908
