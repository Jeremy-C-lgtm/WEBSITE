"""Plot test clip frame count against prediction confidence."""

from pathlib import Path

import matplotlib.pyplot as plt


ROWS = [
    ("A/0176", 452, 0.925, True),
    ("A/0151", 84, 0.512, False),
    ("A/0069", 88, 0.947, False),
    ("A/0065", 58, 0.920, True),
    ("A/0029", 44, 0.832, True),
    ("A/0007", 71, 0.946, False),
    ("A/0008", 60, 0.937, True),
    ("A/0130", 122, 0.689, False),
    ("A/0173", 152, 0.642, False),
    ("A/0028", 276, 0.687, False),
    ("A/0161", 203, 0.578, True),
    ("A/0195", 136, 0.947, False),
    ("A/0032", 50, 0.940, False),
    ("A/0041", 71, 0.936, True),
    ("A/0067", 61, 0.923, True),
    ("A/0072", 40, 0.949, False),
    ("A/0080", 88, 0.937, True),
    ("A/0006", 71, 0.947, False),
    ("A/0034", 44, 0.922, False),
    ("A/0185", 390, 0.936, True),
    ("B/0136", 54, 0.860, False),
    ("B/0103", 55, 0.824, False),
    ("B/0123", 178, 0.931, False),
    ("B/0082", 214, 0.949, True),
    ("B/0051", 150, 0.941, False),
    ("B/0162", 148, 0.911, True),
    ("B/0055", 92, 0.948, True),
    ("B/0131", 150, 0.943, False),
    ("B/0179", 159, 0.948, True),
    ("B/0159", 84, 0.940, True),
    ("B/0068", 84, 0.934, False),
    ("B/0038", 38, 0.924, True),
    ("B/0164", 116, 0.935, False),
    ("B/0145", 86, 0.949, True),
    ("B/0190", 128, 0.940, False),
    ("B/0028", 202, 0.904, True),
    ("B/0160", 140, 0.921, False),
    ("B/0017", 94, 0.926, True),
]


def main():
    output = Path(
        "logs/rocm_curriculum_20_then_60_darkened50_420_20260621/"
        "test_frames_vs_confidence.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    for correct, color, marker, label in [
        (True, "#16835f", "o", "Correct"),
        (False, "#c33f3f", "x", "Incorrect"),
    ]:
        selected = [row for row in ROWS if row[3] is correct]
        ax.scatter(
            [row[1] for row in selected],
            [row[2] * 100 for row in selected],
            color=color,
            marker=marker,
            s=65,
            alpha=0.85,
            linewidths=1.7,
            label=label,
        )

    ax.set_xlabel("Frames in clip")
    ax.set_ylabel("Prediction confidence (%)")
    ax.set_title("Test Confidence vs. Clip Frame Count")
    ax.set_ylim(45, 100)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    print(output.resolve())


if __name__ == "__main__":
    main()
