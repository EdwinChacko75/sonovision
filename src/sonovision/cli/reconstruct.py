"""Hydra reconstruct workflow."""

import hydra
from omegaconf import DictConfig

from sonovision.cli.common import run
from sonovision.utils.hydra import config_directory


@hydra.main(version_base="1.3", config_path=config_directory(), config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg, stage="reconstruct")


if __name__ == "__main__":
    main()
