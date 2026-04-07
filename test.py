import torch
from torch.utils.data import DataLoader
from model import UNET
from dataset import SegamentationDataset  # your dataset class
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = UNET()
model.to(device)

# Load saved weights
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()
print("Model loaded successfully!")


test_dataset = SegamentationDataset("data/test", "data/test_mask")
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)


def visualize_prediction(model, val_loader, device):
    # put model in evaluation mode this -> Dropout gets turned off.
    model.eval()

    # Take one batch from validation
    images, masks = val_loader

    images = images.to(device)
    masks = masks.unsqueeze(1).to(device)

    # This means don't calculate gradients.
    with torch.no_grad():
        # we predict the output
        outputs = model(images)
        # make the output into prob
        preds = torch.sigmoid(outputs)
        # if the value is > 0.5 change that to 1 else 0
        preds = (preds > 0.5).float()

    # Move to CPU for plotting
    # Permte is used to change the shape of the from 3, H, W to H, W, 3
    # Because matplotlib expects this format
    image = images[0].cpu().permute(1, 2, 0)
    # removes extra dimenstion that is (1, H, W) to (H, W)
    mask = masks[0].cpu().squeeze()
    pred = preds[0].cpu().squeeze()

    # Plot
    # [Image, Groud truth | Prediction]
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))

    ax[0].imshow(image)
    ax[0].set_title("Image")
    ax[0].axis("off")

    ax[1].imshow(mask, cmap="gray")
    ax[1].set_title("Ground Truth")
    ax[1].axis("off")

    ax[2].imshow(pred, cmap="gray")
    ax[2].set_title("Prediction")
    ax[2].axis("off")

    plt.show()


data_iter = iter(test_loader)

while True:
    try:
        batch = next(data_iter)
        visualize_prediction(model, batch, device)
    except StopIteration:
        break
