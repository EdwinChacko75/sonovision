# Compute: local GPUs and the shared AWS instance

New to AWS? Start with [the step-by-step walkthrough](aws_walkthrough.md); this page is the
short reference for the same workflow.

**Picking a local GPU.** `CUDA_VISIBLE_DEVICES` indexes GPUs in CUDA's default order, which is
fastest-first and does **not** match `nvidia-smi`'s index on a mixed machine. Export
`CUDA_DEVICE_ORDER=PCI_BUS_ID` first so both agree, then choose a GPU that `nvidia-smi` shows idle
(other people's jobs run on this machine).

Development and small runs use the university multi-GPU machine. Larger runs use **one**
persistent GPU instance in the team AWS account (us-east-2, quota: 8 G/VT vCPUs on demand,
which fits exactly one 8-vCPU G instance). The instance in use is a `g6.2xlarge` (NVIDIA L4, 24 GB).
`scripts/aws/instance.sh launch` asks for a `g5.2xlarge` first and falls back to `g6.2xlarge`, then
`g4dn.2xlarge`, when a zone has no capacity.

## Workflow

| step | command | notes |
|---|---|---|
| sign in | `aws-sono` (alias for `aws sso login --profile student-power-user-216241083409`) | temporary credentials, expire after hours |
| first launch | `scripts/aws/instance.sh launch` | once, ever. 200 GB gp3 root, Deep Learning base AMI (Ubuntu 22.04, NVIDIA driver) |
| each session | `make aws-start` → `scripts/aws/instance.sh push-creds` → `make aws-ssh` | `push-creds` copies your SSO credentials so S3 works on the instance |
| first time on the box | `scripts/aws/instance.sh bootstrap` | clones the repo over your forwarded SSH agent, creates `.venv`, pulls `data/raw` and `data/cache` from S3 |
| end of session | on the box: `sonovision-sync push outputs/<run> --tier checkpoints` for each run worth keeping (records were pushed automatically when the run ended); locally: `make aws-stop` | **stop, never terminate**: the disk, venv and data persist; a stopped instance costs only its volume (~16 USD/month for 200 GB) |
| see what is running | `make aws-status` | lists our instance and every other instance in the shared account |

Costs while running are about 1 USD/hour for the g6.2xlarge. Leaving it running overnight
by mistake costs roughly 12 to 15 USD, so `make aws-stop` is part of finishing a session.

## When `start` reports InsufficientInstanceCapacity

A stopped instance is pinned to its availability zone, and the G-family zones in us-east-2 run
out of capacity at times (seen on 2026-11-26 for g6.2xlarge in us-east-2a). Options, cheapest first:

1. Retry `make aws-start` later; capacity usually returns within hours.
2. Run on the university GPUs meanwhile; the repo and data are identical.
3. Snapshot the stopped instance once with `scripts/aws/instance.sh image`, then launch the
   resulting AMI in any zone with `AMI=ami-... NAME=sonovision-gpu-2 scripts/aws/instance.sh launch`
   (the launcher tries every zone and falls back g5 -> g6 -> g4dn). Snapshot storage costs a
   few USD/month; terminate the old instance afterwards and delete its root volume (the launcher marks
   the volume to survive termination, so it is billed until it is deleted).

## Data

`s3://sonovision-capstone-216241083409/data/raw/` holds the canonical copies of raw datasets
(`make aws-upload-data` from a machine that has them). The instance's `bootstrap` syncs them to
`~/data/raw`, so no dataset is ever downloaded from its publisher more than once. The bucket is
private with public access blocked. Raw data, checkpoints and outputs never enter Git.

`s3://sonovision-capstone-216241083409/data/cache/` holds the preprocessed caches next to the
raw data (`make aws-upload-cache` after building one; `make aws-pull-data` fetches raw and
cache together on a new machine, and `bootstrap` does the same on the instance). The TRUSTED
cache is 59 NPZ files, about 20 GB, each a downsampled volume that takes minutes to rebuild
from the gzipped NIfTI. The loader checks every entry against the SHA-256 of the raw image and mask files and the schema
version, so a stale cache is rebuilt rather than trusted. The cache is derived TRUSTED data
and carries the same data-use agreement: it stays in the private bucket and on machines of
people who have signed the DUA, never in Git or a public location.

`data/cache/reconstructions/` is the reconstruction cache (`configs/cache/default.yaml`): one
NPZ plus JSON sidecar per compounded volume, keyed by the exact frames and reconstructor
parameters, so a segmenter row or a training run never recompounds a kidney that an earlier run
already produced (about 50 s per kidney, an hour per DynUNet training). It travels with the same
`aws-upload-cache` / `aws-pull-data` commands and the same DUA rule. Disable per run with
`cache.reconstructions=off`; delete `data/cache/reconstructions/<method>/` to prune.

## Run outputs and the reconstruction cache in S3

`sonovision-sync` wraps `aws s3 sync` so that outputs survive a dead disk without anyone copying
by hand. The bucket mirrors the local tree:

| local | bucket | command |
|---|---|---|
| `outputs/<run>/` | `s3://sonovision-capstone-216241083409/outputs/<run>/` | `sonovision-sync push outputs/<run> --tier records\|artefacts\|checkpoints\|all`, `sonovision-sync pull <run> --tier ...`, `sonovision-sync list [prefix]` |
| `data/cache/reconstructions/` | `s3://.../data/cache/reconstructions/` | `sonovision-sync push-cache`, `sonovision-sync pull-cache` (also carried by `make aws-upload-cache` / `aws-pull-data`) |

Tiers are cumulative. `records` is `metrics.json`, `metadata.json`, configs, logs, tables,
figures and `git_diff.patch` (a run from a checkout with uncommitted changes saves its tracked edits
and every untracked file under `src/`, `configs/` and `scripts/` there, byte for byte, next to
`environment.json`; files the patch leaves out are listed as `diff_skipped`): a few MB per run. `artefacts` adds the reconstructed and segmented volumes, frame arrays,
withheld renders and the viewer's VTI/STL exports (20 to 40 MB per subject). `checkpoints` adds
`*.ckpt` and TensorBoard logs: the expensive part of a neural run, 16 to 530 MB per subject (Ultra-NeRF 16, ImplicitVol 29,
UltraGauss-100k 201, UltraGauss-300k 530). `all`
adds everything else except foundation-model weight files (`*.pt`, `*.pth`, `*.safetensors`),
which never belong in a run directory. Trained nnU-Net model folders (`outputs/nnunet/`) hold their
weights as `.pth` files, so `sonovision-sync` does not push them at any tier: use the manual
`aws s3 sync` in the "AWS" section of [nnunet.md](nnunet.md#aws).

Run names are paths under `outputs/` and nest the way `hydra.run.dir` nests them: a run started
without `hydra.run.dir=` lives at `<experiment>/<timestamp>`, so `sonovision-sync list` shows the
experiments and `sonovision-sync list <experiment>` the runs below one; `pull <experiment>` would
mirror every run under it.

Every evaluate, reconstruct, segment, benchmark, viewer (after its exports are written) and train
run pushes its own `records` tier when it finishes (`sync.after_run: records` in
`configs/sync/default.yaml`; `sync.after_run=null` disables it, and the smoke experiments, `trusted_freehand` and
`ultrabones_realism` set that;
`synth` writes a dataset manifest, not a run, and never pushes). A push that fails, for instance
because the SSO token expired, is logged and does not fail the run, and one still running after
`sync.timeout_s` (600 s; null or 0 for no limit) is abandoned the same way: push it later. An
abandoned push of a file above 8 MB can leave an incomplete multipart upload behind, invisible to
`aws s3 ls` but billed; give the bucket a lifecycle rule that aborts incomplete multipart uploads
after a day (`AbortIncompleteMultipartUpload`), which the account owner sets once. The job log in the bucket ends where the push started (the push's own outcome is
only in the local log); a later `sonovision-sync push` refreshes it. Volumes and checkpoints are
pushed on request (`make sync-push RUN=outputs/<run> TIER=checkpoints`), so decide per run what
is worth keeping. The tool refuses paths outside the output root and the `outputs/aws` mirror
written by `make aws-pull-outputs` (so a mirror can never be pushed back under itself), never
uploads `weights/` (MedSAM2 weights must not enter the bucket), never deletes on either side, and
skips `*.tmp`. TRUSTED-derived outputs and cache entries stay in this private bucket under the DUA.

## Shared account etiquette

The account is shared with other student projects; `make aws-status` shows their instances
too. Only touch instances tagged `Project=sonovision`. Teammates use the same instance: add
their public key to `~/.ssh/authorized_keys` on the box, or share `~/.ssh/sonovision-team.pem`
out of band (never through Git or chat logs).
