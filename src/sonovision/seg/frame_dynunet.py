"""The frame segmenter of the 2D DynUNet parity run (``seg=frames_dynunet``).

Kept under its first name for existing configs and runs; every Lightning frame model, whatever its
backbone, loads through :class:`sonovision.seg.frame_model.FrameModelSegmenter`.
"""

from sonovision.seg.frame_model import FrameModelSegmenter


class FrameDynUNetSegmenter(FrameModelSegmenter):
    """:class:`~sonovision.seg.frame_model.FrameModelSegmenter` under the parity run's config name."""


__all__ = ["FrameDynUNetSegmenter"]
