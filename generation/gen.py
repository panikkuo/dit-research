import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import torch

    return (torch,)


@app.cell
def _():
    PathToModel = 'models/checkpont_100.pt'
    return (PathToModel,)


@app.cell
def _(PathToModel, torch):
    model = torch.load(
        PathToModel,
        map_location="cpu",
        weights_only=False,
    )

    print(model.keys())
    print("Epoch:", model["epoch"])
    print("EMA parameters:", len(model["ema"]))
    return (model,)


@app.cell
def _(DiT, model):
    dit = DiT(
        latent_size=32,
        patch_size=2,
        channels=4,
        dim=384,
        depth=11,
        heads=6,
    )

    dit.load_state_dict(model["ema"], strict=True)
    dit = dit.to("cuda").eval()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
