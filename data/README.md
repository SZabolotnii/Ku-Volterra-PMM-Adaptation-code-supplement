# Data access

The real-data validation uses the open Mendeley dataset **Real-World IQ Dataset
for Automatic Radio Modulation Recognition under Multipath Channels**:

- DOI: [10.17632/tjzsbph49x.2](https://doi.org/10.17632/tjzsbph49x.2)
- https://data.mendeley.com/datasets/tjzsbph49x/2

The dataset is **not redistributed here** — please obtain it from the source and
respect its own license. Download it manually and place the HDF5 subsets so the
scripts find them at:

```
data/mendeley_amr/Real-World IQ Dataset for Automatic Radio Modulati/dataset/
  subset_test.h5
  subset_val.h5
  subset_train.h5
```

Each frame is `1024 x 2` (in-phase / quadrature), with 7 modulation classes
(`y_mod = 0..6`), two channel states (`y_chan`: `0` = clean, `1` = multipath) and
SNR in dB (`y_snr`). The path is configurable through the `--h5` flag of
`run_mendeley_real_iq_benchmark.py`.

The synthetic gates (G0–G6) and the spectral-penalty sweep need **no external
data** — they generate controlled signals internally.
