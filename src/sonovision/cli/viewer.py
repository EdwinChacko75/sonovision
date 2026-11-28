"""Interactive educational viewer, with headless artifact export."""

from pathlib import Path

import hydra
from omegaconf import DictConfig

from sonovision.cli.common import run, sync_run_outputs
from sonovision.data.io import load_sweep, load_volume
from sonovision.utils.hydra import config_directory


def _boolean(value: bool | str) -> bool:
    if isinstance(value, bool):
        return value
    if value.lower() not in {"true", "false"}:
        raise ValueError("viz.off_screen must be true or false")
    return value.lower() == "true"


@hydra.main(version_base="1.3", config_path=config_directory(), config_name="config")
def main(cfg: DictConfig) -> None:
    from sonovision.viz.viewer import EducationalViewer

    if cfg.viz.backend != "pyvista":
        raise ValueError("Only the PyVista viewer is implemented")
    source = cfg.get("input_dir")
    output = None
    if source is None:
        output = run(cfg, stage="segment", sync=False)  # pushed below, once the exports exist
        source = next(path.parent for path in sorted(output.glob("*/reconstruction.nii.gz")))
    source = Path(source)
    volume = load_volume(source / "reconstruction.nii.gz")
    segmentation = load_volume(source / "segmentation.nii.gz") if (source / "segmentation.nii.gz").exists() else None
    frame_path = source / "withheld.npz" if (source / "withheld.npz").exists() else source / "fitting.npz"
    sweep = load_sweep(frame_path) if frame_path.exists() else None
    off_screen = _boolean(cfg.viz.off_screen)
    viewer = EducationalViewer(
        volume,
        segmentation,
        sweep,
        off_screen=off_screen,
        window_size=tuple(cfg.viz.window_size),
        interactive=not off_screen,
    )
    try:
        viewer.export(source / "visualization", formats=tuple(cfg.viz.export.formats))
        if not off_screen:
            viewer.show()
    finally:
        viewer.close()
    if output is not None:
        sync_run_outputs(cfg, output)


if __name__ == "__main__":
    main()
