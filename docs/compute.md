# Compute: local GPUs and the shared AWS instance

Development and small runs use the university multi-GPU machine. Larger runs use **one**
persistent GPU instance in the team AWS account (us-east-2, quota: 8 G/VT vCPUs on demand,
which fits exactly one `g5.2xlarge`, A10G 24 GB).

## Workflow

| step | command | notes |
|---|---|---|
| sign in | `aws-sono` (alias for `aws sso login --profile student-power-user-216241083409`) | temporary credentials, expire after hours |
| first launch | `scripts/aws/instance.sh launch` | once, ever. 200 GB gp3 root, Deep Learning base AMI (Ubuntu 22.04, NVIDIA driver) |
| each session | `make aws-start` → `scripts/aws/instance.sh push-creds` → `make aws-ssh` | `push-creds` copies your SSO credentials so S3 works on the instance |
| first time on the box | `scripts/aws/instance.sh bootstrap` | clones the repo over your forwarded SSH agent, creates `.venv`, pulls `data/raw` from S3 |
| end of session | on the box: `aws s3 sync ~/sonovision/outputs s3://sonovision-capstone-216241083409/outputs`; locally: `make aws-stop` | **stop, never terminate**: the disk, venv and data persist; a stopped instance costs only its volume (~16 USD/month for 200 GB) |
| see what is running | `make aws-status` | lists our instance and every other instance in the shared account |

Costs while running are about 1.2 USD/hour for the g5.2xlarge. Leaving it running overnight
by mistake costs ~15 USD, so `make aws-stop` is part of finishing a session.

## Data

`s3://sonovision-capstone-216241083409/data/raw/` holds the canonical copies of raw datasets
(`make aws-upload-data` from a machine that has them). The instance's `bootstrap` syncs them to
`~/data/raw`, so no dataset is ever downloaded from its publisher more than once. The bucket is
private with public access blocked. Raw data, checkpoints and outputs never enter Git.

## Shared account etiquette

The account is shared with other student projects; `make aws-status` shows their instances
too. Only touch instances tagged `Project=sonovision`. Teammates use the same instance: add
their public key to `~/.ssh/authorized_keys` on the box, or share `~/.ssh/sonovision-team.pem`
out of band (never through Git or chat logs).
