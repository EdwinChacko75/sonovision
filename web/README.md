# Gaussian splatting viewer

Browser view of an anisotropic Gaussian reconstruction, for a presentation. Drag to orbit, and cut the cloud with a plane so the inside can be shown on a slide. The page is a static Vite build and deploys on Vercel with the project root set to `web/`.

It does not change the training code or the existing `sonovision-web` viewer.

Educational research prototype. Not for diagnosis.

The first view is a **synthetic kidney-shaped phantom**, so the site works before any checkpoint is exported. It is not a patient scan and not a trained model. Load a real export to replace it.

## Run locally

```bash
cd web
npm install
npm run dev
```

`npm run build` writes `web/dist`.

## Deploy on Vercel

Import the repository, set **Root Directory** to `web`, and leave the framework as Vite. The build command is `npm run build` and the output is `dist`. No server and no environment variables.

## Load an UltraGauss checkpoint

From the project virtualenv, this reads `store.mu`, `store.l_raw`, `store.c_raw` and `store.a_raw` and writes the JSON the page accepts. It does not write into the run directory.

```bash
python web/scripts/export_ultragauss.py path/to/last.ckpt -o gaussians.json
```

## Load a finished run (real data, any method)

This reads one subject of a run directory through `sonovision-web`'s own loader and helpers (`sonovision.viz.scene`, `sonovision.viz.compare`), for compounding, ImplicitVol, Ultra-NeRF or UltraGauss alike. The file carries the review layers of `sonovision-web` for this page:

- the reconstruction as Gaussians in world millimetres, kept near the organ and thinned evenly to 12,000;
- predicted, expert, false-positive and false-negative surfaces (**Segmentation** in the left panel);
- withheld frames as measured | reconstructed | error with expert (green) and predicted (red) outlines, Worst / Median / Best by stored PSNR, and **Withheld frame in 3D** placing the frame at its pose;
- the run's stored scores and the dataset citation (right panel).

Run it on the machine that holds the runs (`--data-root` as for `sonovision-web`; without the dataset, `--no-reference` drops the expert layers):

```bash
python web/scripts/export_run.py outputs/trusted-nnunet3d-v1-test-lcc --subject 263L --data-root "$SONOVISION_DATA_ROOT" -o 263L.json
```

To try everything on a laptop without patient data, make a synthetic run first (no GPU or torch):

```bash
python web/scripts/make_demo_run.py /tmp/sv-demo
python web/scripts/export_run.py /tmp/sv-demo/compounding --subject synthetic_001000 -o /tmp/sv-demo/demo.json
```

`--mask predicted` (default) keeps voxels within `--margin-mm` (4) of the run's segmentation, `expert` of the dataset's labels, `none` the whole volume; `--label N` keeps one structure. `--frames N` (24) caps the withheld frames; `--no-surfaces` drops the meshes. It prints the dataset citation when the run has one. TRUSTED data stays under its data-use agreement after export: cite it on any slide that shows it, and do not put the JSON on the public Vercel site.

## UltraGauss checkpoint options

`--max 20000` (the default) keeps the strongest Gaussians so a laptop stays smooth on stage. `--max 0` keeps every Gaussian that passes `--min-opacity`. Drop the file on the page, or use **Load JSON**.

Flat arrays, or nested arrays of the same lengths:

```json
{
  "name": "263L",
  "positions": [0.1, 0.2, 0.3],
  "scales": [0.02, 0.03, 0.02],
  "quaternions": [0, 0, 0, 1],
  "intensity": [0.4],
  "opacity": [0.8]
}
```

`positions` is xyz. `scales` is one value or xyz principal standard deviations. `quaternions` is xyzw and may be omitted. The viewer recentres the cloud to fit the camera.

## Controls

**Splats** draws each Gaussian as a screen-space elliptical splat. **Ellipsoids** draws the same Gaussians as meshes, which gives a harder cut face. **Clip plane** drops one side of a plane; the gold-white frame is the cut. **H** hides the panels for a clean grab, **C** toggles the clip, **[** and **]** move it.
