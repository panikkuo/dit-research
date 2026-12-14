import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    from pathlib import Path

    import pandas as pd
    import matplotlib.pyplot as plt

    import re
    import matplotlib as mpl
    from matplotlib.ticker import MaxNLocator, LogLocator, NullFormatter

    return Path, pd, plt


@app.cell
def _(Path, pd, plt):
    _output_dir = Path("generated/images/graphs")
    _output_dir.mkdir(parents=True, exist_ok=True)

    with plt.style.context("default"):
        for _dataset in (25, 50, 100):
            _fig, _ax = plt.subplots(figsize=(8, 5))

            # Inset: epochs 100–300
            _inset = _ax.inset_axes([0.30, 0.38, 0.65, 0.37])

            _zoom_values = []

            for _params in (10, 20, 30):
                _df = pd.read_csv(
                    Path(f"models/model{_params}M_dataset{_dataset}/loss.csv")
                ).sort_values("epoch")

                _line, = _ax.plot(
                    _df["epoch"],
                    _df["mean_mse"],
                    linewidth=1.5,
                    label=f"DiT ({_params}M parameters)",
                )

                _zoom = _df[_df["epoch"].between(100, 300)]

                _inset.plot(
                    _zoom["epoch"],
                    _zoom["mean_mse"],
                    color=_line.get_color(),
                    linewidth=1.2,
                )

                _zoom_values.extend(_zoom["mean_mse"].tolist())

            # Main plot
            _ax.set_title(f"Dataset {_dataset}%", fontsize=15, pad=14)
            _ax.set_xlabel("Epoch", fontsize=12)
            _ax.set_ylabel("Mean squared error", fontsize=12)

            _ax.tick_params(labelsize=10)
            _ax.spines["top"].set_visible(False)
            _ax.spines["right"].set_visible(False)
            _ax.grid(axis="y", alpha=0.15)

            _ax.legend(
                loc="upper right",
                frameon=False,
                fontsize=9,
            )

            # Inset formatting
            _inset.set_xlim(100, 300)

            if _zoom_values:
                _ymin = min(_zoom_values)
                _ymax = max(_zoom_values)
                _padding = max((_ymax - _ymin) * 0.1, 1e-6)

                _inset.set_ylim(
                    _ymin - _padding,
                    _ymax + _padding,
                )

            _inset.set_xticks([100, 150, 200, 250, 300])
            _inset.tick_params(labelsize=8, length=3)
            _inset.grid(axis="y", alpha=0.15)
            _inset.set_title("Epochs 100–300", fontsize=10, pad=6)

            for _spine in _inset.spines.values():
                _spine.set_color("#999999")
                _spine.set_linewidth(0.7)

            _ax.indicate_inset_zoom(
                _inset,
                edgecolor="#888888",
                alpha=0.4,
                linewidth=0.8,
            )

            _fig.tight_layout()
            _fig.savefig(
                _output_dir / f"dataset{_dataset}.png",
                dpi=300,
                bbox_inches="tight",
            )
            plt.close(_fig)
    return


@app.cell
def _(pd):
    for _dataset in (25, 50, 100):
        for _params in (10, 20, 30):
            _df = pd.read_csv(
                f"models/model{_params}M_dataset{_dataset}/loss.csv"
            )

            print(f"\nDataset {_dataset}% | DiT {_params}M")
            print(f"Rows: {len(_df)}")
            print(f"NaN: {_df['mean_mse'].isna().sum()}")
            print(_df.describe().round(6))
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
