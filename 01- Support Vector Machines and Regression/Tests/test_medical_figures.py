import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))

from medical_figures import confusion_panels


def test_two_confusion_panels():
    reports = {name: {"confusion_matrix": np.eye(6).tolist()} for name in ("A", "B")}
    fig = confusion_panels(reports, ["A", "B"], normalized=False)
    assert len(fig.axes) == 2
    assert all(ax.get_visible() for ax in fig.axes)
    plt.close(fig)


def test_confusion_labels_follow_matrix_size():
    reports = {"A": {"confusion_matrix": np.eye(3).tolist()}}
    fig = confusion_panels(reports, ["A"], normalized=True)
    assert len(fig.axes[0].get_xticks()) == 3
    plt.close(fig)
