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
