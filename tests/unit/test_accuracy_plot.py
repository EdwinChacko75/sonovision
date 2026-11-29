"""Labels of the reconstruction-accuracy figure describe what was actually plotted."""

import numpy as np
import pytest

pytest.importorskip("matplotlib")
from scripts.plot_reconstruction_accuracy import example_caption, reference_row


def test_reference_line_is_named_after_the_method_it_shows():
    rows = [("Ultra-NeRF", np.array([30.0])), ("Compounding (gaussian)", np.array([34.0]))]
    assert reference_row(rows)[0] == "Compounding (gaussian)"
    name, values = reference_row(rows[:1])  # no compounding run plotted: the first method stands in
    assert name == "Ultra-NeRF" and values is rows[0][1]


def test_example_caption_says_how_the_frame_was_picked():
    assert "median score of the first method" in example_caption("263L", "f0012", frame_was_chosen=False)
    chosen = example_caption("263L", "f0012", frame_was_chosen=True)
    assert "median" not in chosen and "chosen with --frame" in chosen and "263L, frame f0012" in chosen
