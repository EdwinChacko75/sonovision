# Running jobs on the team AWS GPU: a walkthrough from zero

Written 2026-11-27 for teammates who have never used AWS. It takes you from an empty laptop to a
finished reconstruction or segmentation run on the team's GPU instance, with the results back on
your machine. [compute.md](compute.md) is the short reference card for people who already know
the flow; this document explains every step and why it exists. Nothing here is specific to one method: the
same commands run compounding, Ultra-NeRF, ImplicitVol, UltraGauss, MedSAM2 and DynUNet. Official
nnU-Net is trained on the same instance with its own commands: see the "Commands" and "AWS" sections
of [nnunet.md](nnunet.md#commands).

Educational research prototype; the data on the instance is under a data-use agreement (DUA).
Read section 9 before you copy anything anywhere.

---

## 1. What exists already, in plain words

Three things live in the team's AWS account. You never create them; you use them.

| thing | what it is | name |
|---|---|---|
| the instance | one virtual machine with an NVIDIA L4 GPU (24 GB), 8 CPU cores, 32 GB RAM and a 200 GB disk, in the AWS region `us-east-2` (Ohio). Type `g6.2xlarge`. | tag `Name=sonovision-gpu`, id `i-0297491f78bbb8563` |
| the bucket | private cloud storage holding the raw datasets, the preprocessed caches and copies of run outputs. "S3" is the AWS storage service; a bucket is a top-level folder in it. | `s3://sonovision-capstone-216241083409` |
| the key pair | the SSH key that opens the instance. The private half is a `.pem` file that is never in Git. | `sonovision-team` |

The instance is **persistent**. It was set up once with the repo, a Python environment and the
data, and it keeps all of that on its disk between sessions. You do not rebuild it. Your job each
session is to **start it, use it, stop it**. Stopped means no hourly charge; only the disk is
billed (about 16 USD per month). Running costs about 1 USD per hour. Forgetting to stop it
overnight wastes roughly 12 to 15 USD, so stopping is part of finishing, not an optional step.

The account is shared with other student projects. Their instances show up in listings too.
Only touch resources tagged `Project=sonovision`.

Everything is driven from your laptop by one script, `scripts/aws/instance.sh`, with `make`
shortcuts for the common calls. You almost never open the AWS web console.

---

## 2. One-time setup on your laptop

Do this once per machine. Budget about 30 minutes. Linux and macOS work as written; on Windows
use WSL (Ubuntu) and do everything inside it.

### 2.1 Get access to the AWS account

Access is through "IAM Identity Center" (AWS single sign-on). You need a user in the team account
with the `student-power-user` role. Ask Edwin to add you; you will get an e-mail invitation to set
a password. If `aws sso login` in step 2.3 says your login is not allowed, you have not been added
yet.

You also need **read access to the private GitHub repository** `EdwinChacko75/sonovision` and an
SSH key registered on your GitHub account, because the instance clones the repo over SSH using
your forwarded key (section 2.5).

### 2.2 Install the AWS command-line tool

Install AWS CLI version 2 (version 1 lacks the SSO commands the script uses). Follow the
official installer for your OS: <https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html>.
Check:

```bash
aws --version        # must start with aws-cli/2.
```

### 2.3 Configure the SSO profile

The script expects a profile called `student-power-user-216241083409`. Create it interactively:

```bash
aws configure sso
```

Answer the prompts exactly like this (press Enter to accept a default where none is given):

| prompt | answer |
|---|---|
| SSO session name | `default` |
| SSO start URL | `https://identitycenter.amazonaws.com/ssoins-7223e3d9ba7112d7` |
| SSO region | `us-east-1` |
| SSO registration scopes | `sso:account:access` |
| (browser opens; sign in and approve the code it shows) | |
| account | pick `216241083409` (only one is offered) |
| role | `student-power-user` |
| CLI default client Region | `us-east-2` |
| CLI default output format | `text` |
| CLI profile name | `student-power-user-216241083409` (the suggested default; keep it) |

The SSO region (`us-east-1`) and the working region (`us-east-2`) are different on purpose: the
sign-in service lives in one, the instance in the other. If the account or role prompt does not
appear, the CLI selected the only option automatically; that is fine.

Add a shell alias so you never have to type the profile name again. Append to `~/.bashrc`
(or `~/.zshrc` on macOS):

```bash
alias aws-sono='aws sso login --profile student-power-user-216241083409'
```

Open a new terminal and test:

```bash
aws-sono
aws sts get-caller-identity --profile student-power-user-216241083409
```

The second command prints your account id and role. If it says "Token has expired", run
`aws-sono` again. SSO credentials last a few hours; you will run `aws-sono` at the start of
every session.

If no browser opens (for example over SSH), the login prints a URL and a short code; open the
URL on any device, enter the code, approve.

### 2.4 Get the SSH key for the instance

The instance accepts the team key pair. Two ways to get in; the first is simpler.

**Option A, the shared key.** Ask Edwin for `sonovision-team.pem` through a private channel
(a direct message with a file that you delete after saving, or a USB stick). Never through Git,
a shared drive, or a chat channel other people can read. Save it and lock its permissions:

```bash
mkdir -p ~/.ssh
mv ~/Downloads/sonovision-team.pem ~/.ssh/sonovision-team.pem
chmod 600 ~/.ssh/sonovision-team.pem
```

SSH refuses a key file that other users on your machine can read, so the `chmod` is required.

**Option B, your own key.** Generate one and send the public half to a teammate who already has
access; they append it to `~/.ssh/authorized_keys` on the instance (section 4.4).

```bash
ssh-keygen -t ed25519 -f ~/.ssh/sonovision-own -N ""
cat ~/.ssh/sonovision-own.pub      # send this line; it is safe to share
```

Then every `instance.sh` command needs `PEM=~/.ssh/sonovision-own` in front of it, or put
`export PEM=~/.ssh/sonovision-own` in your `~/.bashrc`.

### 2.5 Make your GitHub key available to the instance

The bootstrap step clones the private repo **on the instance**, authenticating with the SSH key
on **your laptop** through "agent forwarding" (the `-A` flag the script passes to `ssh`). That
only works if your GitHub key is loaded in your local SSH agent. Check and fix:

```bash
ssh-add -l                           # lists loaded keys; "The agent has no identities" means none
ssh-add ~/.ssh/id_ed25519            # load yours (use the file you registered on GitHub)
ssh -T git@github.com                # must say "Hi <your-login>! You've successfully authenticated"
```

On macOS use `ssh-add --apple-use-keychain ~/.ssh/id_ed25519` so it survives reboots. On Linux
the agent is usually started by your desktop session; if `ssh-add` says it cannot connect to the
agent, run `eval "$(ssh-agent -s)"` first.

### 2.6 Clone the repo locally

You need the repo on your laptop because the helper script lives in it.

```bash
git clone git@github.com:EdwinChacko75/sonovision.git
cd sonovision
```

You do **not** need the Python environment or the data locally to drive the instance. Only the
script, `aws`, `ssh`, `scp` and `curl` are used from your side.

### 2.7 Check that you can see the instance

```bash
make aws-status
```

Expected output: one line for our instance (id, type, state `stopped` or `running`, public IP,
launch time), then a list of every instance in the account. If instead you see `no sonovision-gpu
instance`, your profile or region is wrong; re-check 2.3. If you see an SSO error, run
`aws-sono`.

---

## 3. One-time setup on the instance

Already done on the current instance: the repo, the virtual environment, the raw data and the
caches are on its disk. **Skip to section 4 unless** you are launching a fresh instance (section
8) or you want a branch other than `main` checked out there.

For completeness, this is what `scripts/aws/instance.sh bootstrap` does when it is run (it is
idempotent, so re-running it is harmless and is also how you update the checkout):

1. copies `scripts/aws/remote_setup.sh` to the instance and runs it;
2. clones the repo into `~/sonovision` if missing, then `git fetch`, `git checkout $BRANCH`
   (default `main`) and `git pull --ff-only`;
3. installs Python 3.12 (the machine image ships 3.10, the project needs 3.11 or 3.12);
4. creates `~/sonovision/.venv`, installs the CUDA 12.6 PyTorch wheels pinned in the script and
   then the project with all extras;
5. syncs `s3://.../data/raw` and `s3://.../data/cache` to `~/data/raw` and `~/data/cache`, and
   unzips the TRUSTED archive if it has not been extracted;
6. prints the GPU name and whether PyTorch sees CUDA.

The first bootstrap pulls tens of gigabytes from the bucket (the 16 GB TRUSTED archive, which
is then extracted on the instance into another 22 GB, the 20 GB NPZ cache and the Ultra-NeRF
liver examples) and takes 20 to 40 minutes. Later runs only pull what changed. To check out a branch instead of `main`, push the branch first, then:

```bash
BRANCH=feat/my-branch scripts/aws/instance.sh bootstrap
```

---

## 4. Every session: start, connect, work, stop

This is the loop you will repeat. Each line is explained below.

```bash
aws-sono                              # 1. sign in (credentials last a few hours)
make aws-start                        # 2. boot the instance (1 to 2 minutes)
scripts/aws/instance.sh push-creds    # 3. give the instance your AWS credentials for S3
make aws-ssh                          # 4. open a shell on it
#   ... work on the instance (sections 5 and 6) ...
make aws-stop                         # 5. shut it down when you are done
```

### 4.1 Start

`make aws-start` asks AWS to boot the stopped instance, waits until it reports running, then
waits until SSH answers, and prints the public IP. The IP **changes on every start**; the script
looks it up each time, so you never type it.

If it fails with `InsufficientInstanceCapacity`, the Ohio data centre has no free GPU of our type
right now. This is not your mistake. Retry in an hour, work on the university GPUs meanwhile, or
see section 8.3 for moving the instance.

### 4.2 Push credentials

The instance needs AWS credentials of its own to read and write the bucket. `push-creds` exports
your temporary SSO credentials and writes them to `~/.aws/credentials` on the instance. They
expire when your SSO session does (a few hours), so re-run `push-creds` at the start of each
session and again if an `aws s3` command on the instance starts failing with an expired-token
error. Nothing permanent is stored on the box.

### 4.3 Connect

`make aws-ssh` opens an interactive shell as user `ubuntu` with agent forwarding on, so `git
pull` on the instance works with your GitHub key. To run one command without an interactive
shell:

```bash
scripts/aws/instance.sh ssh nvidia-smi
```

### 4.4 Let a teammate in with their own key

If a teammate chose option B in 2.4, paste their public key line in:

```bash
make aws-ssh
echo 'ssh-ed25519 AAAA... their-comment' >> ~/.ssh/authorized_keys
```

### 4.5 Stop

`make aws-stop` shuts the machine down cleanly and waits until AWS confirms `stopped`. Running
jobs die, so finish or sync first (section 6). Check later with `make aws-status` if you are
unsure whether you stopped it.

**Never use `terminate`.** Terminating deletes the instance; our root disk is marked to survive
that, but the venv, the data and anything not synced would have to be rebuilt. Nothing in the
script terminates, and you should not do it from the console either.

---

## 5. Running a job on the instance

### 5.1 Where things are

On the instance:

| path | contents |
|---|---|
| `~/sonovision` | the repo checkout (the branch last bootstrapped) |
| `~/sonovision/.venv` | the Python environment; use `.venv/bin/<tool>` or `source .venv/bin/activate` |
| `~/data/raw`, `~/data/cache` | the datasets and their preprocessed caches, mirrored from the bucket |
| `~/sonovision/outputs` | run outputs; **not** in Git. Each run pushes its records to the bucket when it ends; volumes, checkpoints and nnU-Net models are pushed on request (section 6) |

The data root is therefore `/home/ubuntu/data`, and every command below passes it as
`paths.data_root`. The instance has exactly one GPU, so `CUDA_VISIBLE_DEVICES` is not needed.

### 5.2 Update the checkout first

```bash
cd ~/sonovision
git fetch --all --prune
git checkout main            # or your branch
git pull --ff-only
.venv/bin/pip install -q -e ".[all]"   # only needed if pyproject.toml changed
```

### 5.3 Use tmux so a dropped connection does not kill the run

An SSH session that disconnects (laptop lid closed, Wi-Fi change) kills every process started
from it. Fits take minutes to hours, so always run them inside `tmux`, a terminal multiplexer that
keeps a shell alive on the server.

```bash
tmux new -s run1               # create a session named run1 and enter it
#   ... start the job (5.4) ...
#   press Ctrl-b then d to detach; the job keeps running
tmux attach -t run1            # come back to it, from any later SSH connection
tmux ls                        # list sessions
```

If `tmux` is not found, install it with `sudo apt-get install -y tmux`.

### 5.4 Commands for the standard runs

All of them follow the same pattern: `sonovision-evaluate +experiment=<preset>`, a subject list,
the data root, and a run directory of your choosing under `outputs/`. Pick a run directory name
that says what it is; the default would be a timestamp. The TRUSTED test split is the 8 kidneys
`263L 263R 443R 711L 738R 466L 466R 721L`; `subjects=[...]` restricts a run to a subset, omit it to
run every subject of `split` (default `test`).

Compounding with the threshold segmenter (CPU, about a minute per kidney):

```bash
cd ~/sonovision
.venv/bin/sonovision-evaluate data=trusted subjects=[263L] \
  paths.data_root=/home/ubuntu/data hydra.run.dir=outputs/compounding-263L
```

UltraGauss at N = 100k under the locked protocol (one hour per kidney by design; snapshots at
5 and 20 minutes are saved inside the run):

```bash
.venv/bin/sonovision-evaluate +experiment=trusted_ultragauss subjects=[263L] \
  paths.data_root=/home/ubuntu/data hydra.run.dir=outputs/ultragauss-100k-263L
```

UltraGauss at N = 300k is `+experiment=trusted_ultragauss_300k`; the 8 test fits behind the reported
numbers ran on an 8 GB RTX 2070 at 1.2 to 1.7 GB peak, so it does not need the 24 GB GPU. ImplicitVol is `+experiment=trusted_implicitvol` (about 40 minutes per kidney) and
Ultra-NeRF is `+experiment=trusted_ultranerf` (about 20 minutes per kidney).

Segmenting a compounding reconstruction with the trained DynUNet needs its checkpoint on the
instance (copy it from whoever has it, or pull it from the bucket's `outputs/`; see 6.2):

```bash
.venv/bin/sonovision-evaluate data=trusted seg=dynunet_kidney device=cuda split=test \
  seg.checkpoint_path=outputs/trusted-dynunet-v1/last.ckpt \
  paths.data_root=/home/ubuntu/data hydra.run.dir=outputs/dynunet-test
```

MedSAM2 needs its weights, which are research-use only and never in Git or the bucket. Download
them once onto the instance, then run with oracle box prompts:

```bash
mkdir -p ~/sonovision/weights
curl -L -o ~/sonovision/weights/MedSAM2_latest.pt \
  https://huggingface.co/wanglab/MedSAM2/resolve/main/MedSAM2_latest.pt
SAM2_BUILD_CUDA=0 .venv/bin/pip install -q -e ".[medsam2]"
.venv/bin/sonovision-evaluate data=trusted seg=medsam2 device=cuda subjects=[263L] \
  eval.segmentation.prompts.source=reference_oracle paths.weights_dir=/home/ubuntu/sonovision/weights \
  paths.data_root=/home/ubuntu/data hydra.run.dir=outputs/medsam2-263L
```

Scoring a saved UltraGauss snapshot instead of refitting (this is how the 5 and 20 minute rows
are produced):

```bash
.venv/bin/sonovision-evaluate +experiment=trusted_ultragauss subjects=[263L] \
  recon.checkpoint_path=outputs/ultragauss-100k-263L/reconstruction_training/263L/snapshot_t05min.ckpt \
  recon.snapshot_minutes=[] paths.data_root=/home/ubuntu/data hydra.run.dir=outputs/ultragauss-100k-263L_t05
```

To see every option a preset resolves to before running it:

```bash
.venv/bin/sonovision-evaluate +experiment=trusted_ultragauss --cfg job --resolve | less
```

### 5.5 Several kidneys in one go

The CLI processes the subjects you list one after another in a single process, so the plain way
is `subjects=[263L,263R,443R]`. For a queue that survives one failure and writes one directory
per kidney, a shell loop inside tmux is enough:

```bash
for s in 263L 263R 443R 711L 738R 466L 466R 721L; do
  .venv/bin/sonovision-evaluate +experiment=trusted_ultragauss subjects=[$s] \
    paths.data_root=/home/ubuntu/data hydra.run.dir=outputs/ultragauss-100k/$s \
    > outputs/ultragauss-100k-$s.log 2>&1 || echo "FAILED $s"
done
```

Eight one-hour fits are eight hours of instance time (about 8 USD). The GPU is not shared with
anyone else, so wall-clock budgets such as UltraGauss's `max_time` are exact here, unlike on the
university machine.

### 5.6 Watching a run

From a second tmux window (`Ctrl-b c` opens one, `Ctrl-b n` cycles):

```bash
nvidia-smi                                   # GPU utilisation and memory; 0 % means it is not running
tail -f outputs/ultragauss-100k-263L.log     # the log you redirected to
ls outputs/ultragauss-100k-263L/263L/        # metrics.json appears when the subject is done
.venv/bin/tensorboard --logdir outputs/ultragauss-100k-263L --port 6006
```

TensorBoard on the instance is reachable from your laptop by tunnelling the port through SSH
(the firewall only allows port 22, which is why the tunnel is needed). Take the IP from
`make aws-status`, then in a second terminal on your laptop:

```bash
ssh -i ~/.ssh/sonovision-team.pem -N -L 6006:localhost:6006 ubuntu@<ip>
# leave it running and open http://localhost:6006 in your browser
```

### 5.7 What a finished run contains

The run directory holds one folder per subject plus run-level records:

| path | contents |
|---|---|
| `<subject>/metrics.json` | every metric for that subject; this is what `sonovision-results` reads |
| `<subject>/reconstruction.nii.gz`, `segmentation.nii.gz` | the exported volume and label map, each with a JSON sidecar |
| `<subject>/withheld.npz`, `withheld_rendered.npz` | the planes the method never saw and what it rendered for them |
| `<subject>/fitting.npz` | the frames it was fitted on |
| `reconstruction_training/<subject>/` | neural methods only: `last.ckpt`, UltraGauss snapshots `snapshot_t05min.ckpt` and `snapshot_t20min.ckpt`, `training.json`, `membership.json` (fitted versus validation frames) and the TensorBoard folder `tb` |
| `splits.json`, `config.yaml`, `environment.json`, `evaluate.log` | the patient-grouped split, the resolved configuration, installed package versions and the log |

Aggregate several runs on their common subjects with:

```bash
.venv/bin/sonovision-results compounding=outputs/compounding ultragauss=outputs/tables/ultragauss-100k \
  --split outputs/compounding/splits.json:test --out outputs/tables/my-table
```

`sonovision-results` reads `<run>/<subject>/metrics.json`. The per-kidney loop of section 5.5 writes
`outputs/ultragauss-100k/<subject>/<subject>/metrics.json`, one level deeper, so collect those first
with the links below (read from the code, not run here):

```bash
mkdir -p outputs/tables/ultragauss-100k
for s in 263L 263R 443R 711L 738R 466L 466R 721L; do
  ln -sfn "$PWD/outputs/ultragauss-100k/$s/$s" outputs/tables/ultragauss-100k/$s
done
```

That folder is what the command above passes as `ultragauss=`.

---

## 6. Getting results off the instance

Outputs are not in Git. Every evaluate, reconstruct, segment, benchmark and train run pushes its
`records` tier (metrics, metadata, configs, logs, tables and figures) to the bucket by itself when it
ends (`sync.after_run: records` in `configs/sync/default.yaml`). The smoke experiments,
`trusted_freehand` and `ultrabones_realism` switch that off. A push that fails, for example on an expired token, is logged and does not fail the run.
Volumes and checkpoints stay on the instance's disk, the only copy, until you push them. Two routes.

### 6.1 Through the bucket (preferred for anything you want to keep)

On the instance, after the run, push what is worth keeping with `sonovision-sync`
([compute.md](compute.md#run-outputs-and-the-reconstruction-cache-in-s3) describes the tiers):

```bash
cd ~/sonovision
.venv/bin/sonovision-sync push outputs/ultragauss-100k --tier checkpoints   # records, volumes, *.ckpt
```

A push only uploads files that are new or changed, so running it often is cheap. Checkpoints
are large (hundreds of MB for UltraGauss at 300k); if you only want the numbers, the automatic
`records` push is enough, and `--tier records` repeats it by hand.

`sonovision-sync` never uploads `*.pt`, `*.pth` or `*.safetensors` files, so a trained nnU-Net model
folder still needs the manual command from the "AWS" section of [nnunet.md](nnunet.md#aws):

```bash
aws s3 sync ~/sonovision/outputs/nnunet s3://sonovision-capstone-216241083409/outputs/nnunet
```

On your laptop, from the repo (the environment active and `aws-sono` signed in):

```bash
export AWS_PROFILE=student-power-user-216241083409
sonovision-sync pull ultragauss-100k --tier artefacts   # one run -> outputs/ultragauss-100k
# or everything under outputs/ in the bucket -> outputs/aws/
make aws-pull-outputs
```

### 6.2 Direct copy with scp

For a single file or folder, `scp` through the same key works without the bucket. Get the IP
from `make aws-status`, then:

```bash
scp -i ~/.ssh/sonovision-team.pem -r ubuntu@<ip>:~/sonovision/outputs/ultragauss-100k-263L ./outputs/
scp -i ~/.ssh/sonovision-team.pem outputs/trusted-dynunet-v1/last.ckpt ubuntu@<ip>:~/sonovision/outputs/trusted-dynunet-v1/
```

The second line is how a checkpoint gets onto the instance when it is not in the bucket.

### 6.3 Then stop

```bash
make aws-stop
```

---

## 7. Putting data into the bucket

Only needed when a dataset or cache is new. Raw datasets live under `data/raw/<name>` next to
your local checkout (the script resolves `../data` relative to the repo), caches under
`data/cache`.

```bash
make aws-upload-data         # local data/raw   -> bucket data/raw   (skips part files and logs)
make aws-upload-cache        # local data/cache -> bucket data/cache
make aws-pull-data           # the reverse, for a new laptop or teammate
```

After uploading, `scripts/aws/instance.sh bootstrap` on the instance pulls the new files (it is
the only step that syncs the bucket to the instance). Uploading from the university network is
fast; a 16 GB archive from home takes an hour or more.

---

## 8. Rare operations

### 8.1 Allow SSH from a new network

The firewall ("security group") allows SSH only from IP addresses that have been added. The
launch added Edwin's; from a new network (home, a café, a different campus building) run:

```bash
scripts/aws/instance.sh allow-ip
```

It finds your current public IP and opens port 22 for it. Symptom when this is missing:
`make aws-ssh` hangs and then times out, while `make aws-status` says `running`.

### 8.2 Launch a brand-new instance

Only if the existing one is gone. The script refuses if one named `sonovision-gpu` exists.

```bash
scripts/aws/instance.sh launch
scripts/aws/instance.sh push-creds
scripts/aws/instance.sh bootstrap
```

`launch` picks the latest AWS Deep Learning base image (Ubuntu 22.04 with the NVIDIA driver),
tries `g5.2xlarge` first and falls back to `g6.2xlarge` and `g4dn.2xlarge`, in every availability
zone, until one has capacity. The account's GPU quota is 8 vCPUs, which is exactly one of these
instances; a second one cannot be launched while the first is running.

### 8.3 Move the instance when its zone is out of capacity

A stopped instance is pinned to the zone it was created in. If `make aws-start` keeps failing
with `InsufficientInstanceCapacity` for days:

```bash
make aws-stop                                   # must be stopped for a consistent image
scripts/aws/instance.sh image                   # snapshots disk + environment into an AMI (minutes)
AMI=ami-xxxxxxxx NAME=sonovision-gpu-2 scripts/aws/instance.sh launch   # any zone with capacity
```

Then `NAME=sonovision-gpu-2` in front of every later command, or change the default in the
script. Terminate the old instance from the console afterwards and delete its root volume there too (the
launcher marks the volume to survive termination, so it is billed until it is deleted),
and delete the AMI once the new instance has proven itself.

### 8.4 Change what the script assumes

Every name in the script is an environment variable with a default: `AWS_PROFILE`, `AWS_REGION`,
`NAME`, `TYPE`, `KEY`, `PEM`, `BUCKET`, `DISK_GB`. Override per call, for example
`PEM=~/.ssh/sonovision-own make aws-ssh`.

---

## 9. Rules that are not optional

- **TRUSTED is under a data-use agreement.** Sign it before you use the data (the form is in
  the archive; see `docs/datasets.md`). The raw archive, the extracted volumes and the NPZ cache
  stay on the instance, in the private bucket and on machines of people who signed. Never copy
  them to a personal cloud drive, a public bucket, a shared Google Drive or Git. Figures that
  show TRUSTED frames stay under `outputs/` too.
- **MedSAM2 weights are research and education use only.** Download them on the machine that
  runs them; do not commit them or put them in the bucket.
- **No secrets in Git.** `.pem`, `.env` and `credentials*.json` are gitignored (a file named `credentials` or
  `credentials.csv` is not) and must stay that way.
  Never paste credentials or key contents into chat, issues or pull requests.
- **Stop the instance when you are done.** `make aws-status` confirms it.
- **Never terminate, never touch other projects' instances.** Only `Project=sonovision`.
- **One person at a time on the GPU for timed runs.** Two fits on the same GPU halve each
  other's speed and make wall-clock budgets meaningless. Say in the team chat when you start and
  stop a long run; `nvidia-smi` shows whether someone else is using it.

---

## 10. When something goes wrong

| symptom | cause | fix |
|---|---|---|
| `Token has expired and refresh failed` | SSO session ended | `aws-sono` |
| `no instance named sonovision-gpu` | wrong profile or region | check `~/.aws/config` matches 2.3; `AWS_REGION=us-east-2` |
| `make aws-ssh` hangs, status says running | your IP is not allowed through the firewall | `scripts/aws/instance.sh allow-ip` |
| `Permission denied (publickey)` | wrong or unreadable key | `chmod 600` the pem; or `PEM=...` pointing at your own key if you used option B |
| `UNPROTECTED PRIVATE KEY FILE` | key readable by others | `chmod 600 ~/.ssh/sonovision-team.pem` |
| `git clone` on the instance asks for a password or is denied | GitHub key not forwarded | on your laptop `ssh-add` your key, confirm `ssh -T git@github.com`, reconnect |
| `aws s3 sync` on the instance fails with an expired token | pushed credentials expired | on your laptop `aws-sono` then `scripts/aws/instance.sh push-creds` |
| `InsufficientInstanceCapacity` on start | zone has no free GPU | retry later; or 8.3 |
| job dies when you close your laptop | not in tmux | restart it inside `tmux` (5.3) |
| `CUDA out of memory` | model too large for 24 GB | lower `recon.model.pair_budget` or N for UltraGauss; check `nvidia-smi` that nothing else is running |
| `torch.cuda.is_available()` is `False` | driver or wheel mismatch after an image update | re-run `scripts/aws/instance.sh bootstrap`, which reinstalls the pinned CUDA 12.6 wheels |
| the run directory already exists and is being overwritten | reused `hydra.run.dir` | choose a new name; Hydra does not refuse existing directories |
| surprise charge on the account | instance left running | `make aws-status` from any laptop with access, then `make aws-stop` |

If you are stuck for more than twenty minutes, post the exact command and the last 30 lines of
output in the team chat. Do not paste `~/.aws/credentials`, the pem file, or anything from
`aws configure export-credentials`.
