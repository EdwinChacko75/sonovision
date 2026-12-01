"""``sonovision-nnunet-export``: write an nnU-Net raw dataset from the composed config (see cli/nnunet.py)."""

from sonovision.cli.nnunet import export_main as main

__all__ = ["main"]

if __name__ == "__main__":
    main()
