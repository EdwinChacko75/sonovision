# Data directory (git-ignored)

Datasets are never committed. Expected layout (override with `SONOVISION_DATA_ROOT`):

```
data/
  raw/
    ultra_nerf/      # Ultra-NeRF public dataset (see docs/datasets.md)
    liverusrecon/    # LiverUSRecon (obtained from the authors under their terms)
    trusted/         # TRUSTED kidney 3D US (DUA-restricted; zip + extracted/)
  cache/             # preprocessed caches, e.g. cache/trusted/*.npz (mirrored in S3: make aws-pull-data)
  synthetic/         # output of `sonovision-synth` (inspection only)
```
