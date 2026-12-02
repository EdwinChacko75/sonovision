# Browser viewer (`sonovision-web`)

Educational research prototype only: not clinically validated, never for diagnosis.

`sonovision-web` shows finished runs in a browser. It runs on the machine that holds the runs (for
us, the GPU workstation), renders the 3D view there through EGL, and sends only images to the page.
Nothing is refitted: every picture comes from a run directory and every number from that run's own
`metrics.json`.

- **Review** answers "is the reconstruction and the segmentation good?": reconstruction against the
  source volume, predicted against expert labels, error views, stored scores, several methods and
  the whole cohort.
- **Learn** is the educational display the proposal asks for (deliverable 3): one reconstruction
  with its labelled structures, opacity and clipping to look inside, and each 2D input frame placed
  where it was acquired.

## Install and launch

```bash
pip install -e ".[web]"          # trame-pyvista and its trame stack, on top of the viz extra

sonovision-web review --subject 263L \
    compounding=outputs/trusted-dynunet-v1-test-lcc \
    implicitvol=outputs/postseg-implicitvol-dynunet-lcc \
    ultragauss=outputs/postseg-ultragauss100k-dynunet-lcc \
    ultranerf=outputs/postseg-ultranerf-dynunet-lcc

sonovision-web learn outputs/trusted-dynunet-v1-test-lcc --subject 263L    # predicted labels
sonovision-web learn outputs/<a-segthy-or-synthetic-run> --labels reference  # expert labels, several structures

make view MODE=review SUBJECT=263L RUNS="compounding=outputs/run-a implicitvol=outputs/run-b"
```

Runs are given like `sonovision-results` takes them: a directory, optionally `LABEL=path`. Review
mode refuses runs that withheld different frames (for example a gap-protocol run next to a
fraction-protocol run); open those in separate sessions. The four runs above share one segmenter
(the DynUNet trained on compounded volumes) and the eight test kidneys, and every withheld plane
they show is the plane that was scored.

Frames-route runs (`seg=frames_*`: 2D frame segmentation fused onto the grid) open the same way and can
share a review session with volume-route runs of the same frames; their notice says "frames route".

The command prints one URL, for example `http://127.0.0.1:41237/?secret=...`. Open it from VS Code:
the Remote-SSH session forwards the port automatically. Then Command Palette, **Simple Browser:
Show**, paste the whole URL. A browser on your laptop works with the same URL. The page removes the
key from its address bar after loading, so to reload, paste the URL again. Ctrl+C stops the server.

Options: `--subject` (first subject to open; switch later on the page), `--no-reference` (review
without the dataset on this machine), `--data-root` (where the data lives on this machine, for runs
made elsewhere such as the AWS instance; default `$SONOVISION_DATA_ROOT`, else the run's own paths), `--egl-device N` (GPU used for rendering; on the shared
workstation use one of ours: 0, 1, 5 or 6), `--port` (default: any free port), `--snapshot-dir`
(where **Screenshot** writes; default `viewer/<subject>/` next to the first run, so `outputs/viewer/` for
runs under `outputs/`).

## Review mode

Left panel, top to bottom:

| control | what it does |
|---|---|
| Volume: reconstruction / reference / off | which intensity volume is rendered; *reference* is the source volume resampled onto the reconstruction grid |
| Opacity preset, Opacity, Window | transfer function of the rendered volume; lower opacity or narrow the window to see inside |
| Orthogonal slices, i / j / k, Slice opacity | three physical slices through the shown volume (off by default here; the slice strip shows them flat) |
| Clip, axis, Cut | cuts away everything on one side of a plane, to see the inside of the organ and its surfaces |
| Predicted, Expert (reference) | the segmentation's surface (red) and the expert mask's surface (green), each with its own opacity |
| False positive, False negative | where the prediction adds tissue the expert did not mark (magenta) or misses expert tissue (blue) |
| Observed support | voxels a fitting frame actually touched (compounding and Ultra-NeRF only) |
| Withheld frame in 3D | the current withheld frame, drawn in yellow where its pose puts it |

Right panel:

- **Withheld frames: measured | reconstructed | error.** The real frame the method never saw, the
  reconstruction's plane at that pose, and the absolute difference (black 0 to pale yellow 0.25).
  Green outlines the expert mask on that frame, red the prediction resliced there. The caption gives
  the frame's stored PSNR, SSIM and organ Dice and says where the middle panel comes from: *the
  scored render* (`withheld_rendered.npz`), a *volume reslice, which is what was scored* (compounding
  and other volume methods), or, for neural runs that predate saved renders, a *volume reslice, NOT
  the scored render*. Worst, median and best jump to frames by stored PSNR, so nothing is picked by
  hand.
- **Slice: reference | reconstruction | difference** at the current i, j or k slice, with the same
  outlines; difference is reconstruction minus reference (blue below, red above, ±0.5).
- **Scores for this subject**: the stored values per method.
- **Cohort**: one metric for every subject and method, with the mean; click a subject to open it.

## Learn mode

The reconstruction with one surface per labelled structure, named from the run's label names and
coloured by label id (the same id always has the same colour). Each structure has its own switch and
opacity; the clip and opacity controls open the organ. The **From 2D frames to 3D** slider walks
through the input frames: each is drawn in yellow at its pose in the 3D view, and shown beside the
same plane cut from the reconstruction, with the labels outlined. No scores, no reference volume and
no error layers are shown.

Every configured segmenter today predicts a single foreground label (on TRUSTED, the whole kidney),
so several structures appear only with `--labels reference` on data whose expert masks have several
classes (SegThy expert: thyroid, carotid artery, jugular vein; the synthetic phantom: organ, vessel,
cyst). Parts of the kidney need labels that do not exist yet.

## What the pictures do and do not show

- Overlays are drawn on the reconstruction grid; scores are computed by the pipeline on the
  reference lattice. The page states both Dice values (on TRUSTED 263L they agree to 0.001) and how
  many expert voxels lie outside the reconstruction grid, which the stored Dice counts as missed.
- False-positive and false-negative regions are often thin shells around the organ, so their
  surfaces can look like whole organs; lower the other surfaces' opacity or clip to see their depth.
- Ultra-NeRF's saved volume is a display surrogate (a compounding of its training-plane renders),
  not its field: the page says so, and its withheld planes come from the scored renders.
- References are loaded through the run's own dataset adapter (`<run>/config.yaml`), so review mode
  needs the dataset on this machine; TRUSTED answers from its cache in about 3 s per subject (a cold
  cache takes minutes and fills `data/cache/trusted`). Without the data, review still shows the
  reconstruction, prediction, frames and scores and says the reference is unavailable.

## Privacy and data

The server listens on a loopback address only, and wslink refuses any client without the
per-launch key in the URL; the key is never passed on a command line, where other users of the
machine could read it. All panes travel inside that authenticated connection, never as files.
TRUSTED is under a data-use agreement: what the viewer shows stays with the team, and as
educational material the viewer must cite the dataset; the page shows the citation each run's
`dataset.json` records (Ndzimbong et al., *Scientific Data* 12:615, 2025, for TRUSTED). Screenshots go next
to the runs, to `outputs/viewer/` for runs under `outputs/` (not in Git); do not post TRUSTED pictures outside the team or into the repository.

## Troubleshooting

| symptom | fix |
|---|---|
| Page stays blank or says "Authentication failed" | the key is missing: paste the full printed URL again |
| Nothing at the address | check the VS Code **Ports** panel lists the printed port; the server must still be running |
| EGL or OpenGL errors at start | pick another GPU with `--egl-device`, or check the NVIDIA EGL libraries are installed |
| First subject takes minutes | a cold TRUSTED cache is being filled; later launches take seconds |
| "withholds different frames" | the runs follow different protocols; open them in separate sessions |
