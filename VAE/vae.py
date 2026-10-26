import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import torch
    import matplotlib.pyplot as plt

    from pathlib import Path
    from PIL import Image
    from diffusers import AutoencoderKL
    from torchvision import transforms

    return AutoencoderKL, Image, Path, mo, plt, torch, transforms


@app.cell
def _(torch):
    if not torch.cuda.is_available():
        raise("cuda is not availible")
    else:
        print('Cuda is availible')
    return


@app.cell
def _(Path):
    device = "cuda"
    DATA_DIR = Path("data/COVID-19_Radiography_Dataset/COVID/images")
    VAE_DIR = Path("VAE/sd-vae-ft-mse")
    return DATA_DIR, VAE_DIR, device


@app.cell
def _(AutoencoderKL, VAE_DIR, device):
    vae = AutoencoderKL.from_pretrained(VAE_DIR)
    vae = vae.to(device)
    vae.eval()

    for parameter in vae.parameters():
        parameter.requires_grad_(False)

    vae
    return (vae,)


@app.cell
def _(DATA_DIR):
    image_paths = sorted(DATA_DIR.glob("*.png"))
    len(image_paths), image_paths[:5]
    return (image_paths,)


@app.cell
def _(image_paths, mo):
    image_selector = mo.ui.slider(start=0, stop=len(image_paths) - 1, value=0, label="Image index")
    image_selector
    return (image_selector,)


@app.cell
def _(Image, image_paths, image_selector):
    image_path = image_paths[image_selector.value]
    image = Image.open(image_path).convert("RGB")

    image
    return (image,)


@app.cell
def _(device, image, transforms):
    transform = transforms.Compose([
        transforms.Resize((256, 256), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5],
        ),
    ])

    x = transform(image).unsqueeze(0).to(device)

    x.shape
    return (x,)


@app.cell
def _(torch, vae, x):
    with torch.no_grad():
        posterior = vae.encode(x).latent_dist
        z = posterior.mode()

    z.shape
    return (z,)


@app.cell
def _(torch, vae, z):
    with torch.no_grad():
        reconstruction = vae.decode(z).sample

    reconstruction.shape
    return (reconstruction,)


@app.cell
def _(plt, reconstruction):
    img = reconstruction[0, 1].cpu()
    plt.imshow(img, cmap='bone')
    return


@app.cell
def _(plt, reconstruction, x):
    original = x[0, 1].cpu()
    recon = reconstruction[0, 1].cpu()

    error = (original - recon).abs()

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))

    ax[0].imshow(original, cmap="bone")
    ax[0].set_title("Original")

    ax[1].imshow(recon, cmap="bone")
    ax[1].set_title("Reconstruction")

    im = ax[2].imshow(error, cmap="hot")
    ax[2].set_title("Absolute error")

    for a in ax:
        a.axis("off")

    plt.colorbar(im, ax=ax[2])
    plt.show()
    return error, original, recon


@app.cell
def _(error, original, recon, torch):
    mse = torch.mean((original - recon) ** 2)

    data_range = original.max() - original.min()
    psnr = 20 * torch.log10(data_range / torch.sqrt(mse))

    print("MSE:", mse.item())
    print("PSNR:", psnr.item())
    print("Max error:", error.max().item())
    print("Mean error:", error.mean().item())
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
