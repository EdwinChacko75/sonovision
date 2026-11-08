# Data directory (git-ignored)

Datasets are never committed. Expected layout (override with `SONOVISION_DATA_ROOT`):

```
data/
  raw/
    ultra_nerf/      # Ultra-NeRF public dataset (see docs/datasets.md)
    liverusrecon/    # LiverUSRecon (obtained from the authors under their terms)
  cache/             # preprocessed caches
  synthetic/         # output of `sonovision-synth` (inspection only)
```
