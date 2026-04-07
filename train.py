from model import UNET
import torch.nn as nn
from tqdm import tqdm
import matplotlib.pyplot as plt

# We use dataloader because it automatically create
# ... shuffled batches from our datset efficiently for training
from torch.utils.data import DataLoader

import torch

# This SegmentationDataset is imported from dataset file
from dataset import SegamentationDataset

# SegamentationDataset() gives the path to the train_images and train_masks
# What train_dataset does it get the numeric form of an image in the given index
train_dataset = SegamentationDataset("data/train_images", "data/train_masks")
# dataloader will pass some index value to train_dataset[0] and get the values
# There contains 4 images of 3 channels for (RGB) and 4 images with 1 channel for mask image
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)

# if we want to see weather it works we can use next(iter(train_loader)) which give us the first batch with 4 images
# images, masks = next(iter(train_loader))
# print(images.shape)
# print(masks.shape)

device = "cuda" if torch.cuda.is_available() else "cpu"


model = UNET().to(device)

# This decide how wrong the model is
criterion = nn.BCEWithLogitsLoss()


# pred -> model raw output, target -> ground truth mask, smooth -> tiny number to avoid divion by zero
# Dice loss is used in segmentation tasks to measure overlap between prediction and mask
def dice_loss(pred, target, smooth=1e-6):
    target = target.float()
    # We apply sigmoid to convert them into probabilites
    # Becasue Dice works with probabilitites
    pred = torch.sigmoid(pred)

    # dim= (2, 3) because we have to add only the matix dim 0 -> batch, dim 1-> channel, dim 3 -> height, dim 4 -> width.
    intersection = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))

    # formula for DICE = 2* overlap / (totalpredicted + totaltrue)
    dice = (2.0 * intersection + smooth) / (union + smooth)

    # when we return the dice we get 0 -> no overlap 1 -> Perfect overlap
    # But loss function shuld be miniimized so loss= 1 - dice which gives Dice= 1 and loss= 0 (good)
    return 1 - dice.mean()


def compute_metrics(preds, targets, smooth=1e-6):
    # Pre          Target           Meaning
    # 1             1                  TP
    # 1             0                  FP
    # 0             1                  FN
    # 0             0                  TN
    TP = (preds * targets).sum(dim=(2, 3))
    FP = (preds * (1 - targets)).sum(dim=(2, 3))
    FN = ((1 - preds) * targets).sum(dim=(2, 3))

    # iou= Area of Intersection of boxes / Area of union of boxes
    iou = (TP + smooth) / (TP + FP + FN + smooth)
    # Of all predicted positive how many were correct
    precision = (TP + smooth) / (TP + FP + smooth)
    # of all real positives how many did we detect?
    recall = (TP + smooth) / (TP + FN + smooth)

    return iou.mean(), precision.mean(), recall.mean()


def visualize_prediction(model, val_loader, device):
    # put model in evaluation mode this -> Dropout gets turned off.
    model.eval()

    # Take one batch from validation
    images, masks = next(iter(val_loader))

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


# Use the AdamW algorithm to update all model weight with
# ... learning rate and apply small regualization
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)


# Passing the validation image and validation mask location to get the data
val_dataset = SegamentationDataset("data/val_images", "data/val_masks")
# This is used to create the DataLoader
val_loader = DataLoader(val_dataset, batch_size=2, shuffle=True)


# Dice_score for validation same as before
def dice_score(pred, target, smooth=1e-6):
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()

    intersection = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))

    dice = (2.0 * intersection + smooth) / (union + smooth)

    return dice.mean()


# Hyperparameters for training set
num_epochs = 2
# patience is used for early stopper if the model is not learning it will stop the epoch
patience = 5
counter = 0
# best_dice is use t o save the best model
best_dice = 0

training_index_count = 0

file = open("report.txt", "w")

# Training starts
for epoch in range(num_epochs):
    # This tells pytorch we are in training mode
    # randomly turns neurons off ( only in training) and updates running statistics
    model.train()

    # This store total loss for the epoch
    train_loss = 0

    loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{num_epochs}]")

    for images, masks in loop:
        images = images.to(device)
        # we are unsqueeze because we need to add the channel for mask image which is 1
        # before it will be (4, 256, 256) (batch, height, width) now (batch, channel, height, width) (4, 1, 256, 256)
        masks = masks.unsqueeze(1).to(device)

        # This gives us the predicted image
        outputs = model(images)

        # binary cross entopry loss since we are using binary values as output
        # BCE focuses on pixel-level accuracy
        bce = criterion(outputs, masks)
        # this is dice score
        # Dice measures overlap between predicted mask and ground truth mask
        dice = dice_loss(outputs, masks)

        # Write a single line of text
        with open("report.txt", "a") as file:
            file.write(
                f"Epoch: {epoch+1} | "
                f"Step: {training_index_count} | "
                f"BCE: {bce.item():.4f} | "
                f"Dice Loss: {dice.item():.4f} | "
                "\n"
            )

        training_index_count += 1

        loss = bce + dice

        # we are resetting gradients before computing new ones.
        # If we dont reset them, they keep adding up from previous batches.
        optimizer.zero_grad()
        # This computes gradients which runs backpropagation.
        loss.backward()
        # Update model weights. It uses gradients calculated in .backward()
        optimizer.step()
        # Update total loss in each iteration
        train_loss += loss.item()

        loop.set_postfix(loss=loss.item())

    # Average loss per batch
    train_loss /= len(train_loader)

    # Switch the model to evaluation mode
    model.eval()
    val_loss = 0
    dice_total = 0
    iou_total = 0
    precision_total = 0
    recall_total = 0
    # This tells python do not calculate the gradients
    with torch.no_grad():
        # This itrates through val_batches
        for images, masks in val_loader:
            images = images.to(device)
            masks = masks.unsqueeze(1).to(device)

            # Predict the output
            outputs = model(images)

            preds = torch.sigmoid(outputs)
            preds = (preds > 0.5).float()

            iou, precision, recall = compute_metrics(preds, masks)

            # Calculate the binary cross entropy and dice score
            bce = criterion(outputs, masks)
            dice = dice_loss(outputs, masks)
            loss = bce + dice

            # update the val_loss and dice_total
            val_loss += loss.item()
            dice_total += dice_score(outputs, masks).item()
            iou_total += iou.item()
            precision_total += precision.item()
            recall_total += recall.item()
    # To get the average dice score per batch
    val_dice = dice_total / len(val_loader)
    # Average validation loss
    val_loss /= len(val_loader)

    val_iou = iou_total / len(val_loader)
    val_precision = precision_total / len(val_loader)
    val_recall = recall_total / len(val_loader)

    # This prints the information about the current epoch
    print(
        f"Epoch {epoch+1}: "
        f"Train Loss={train_loss:.4f}, "
        f"Val Loss={val_loss:.4f}, "
        f"Dice={val_dice:.4f}, "
        f"IoU={val_iou:.4f}, "
        f"Precision={val_precision:.4f}, "
        f"Recall={val_recall:.4f}"
    )

    with open("report.txt", "a") as file:
        file.write(
            f"Epoch {epoch+1} Summary:\n"
            f"Train Loss: {train_loss:.4f}\n"
            f"Val Loss: {val_loss:.4f}\n"
            f"Dice Score: {val_dice:.4f}\n"
            f"IoU: {val_iou:.4f}\n"
            f"Precision: {val_precision:.4f}\n"
            f"Recall: {val_recall:.4f}\n"
            f"{'-'*50}\n"
        )
    # To visualize the prediction we made
    visualize_prediction(model, val_loader, device)

    # This is used to print the best model
    if val_dice > best_dice:
        best_dice = val_dice
        counter = 0
        torch.save(model.state_dict(), "best_model.pth")
    else:
        counter += 1

    # Early stopper
    if counter >= patience:
        print("Early Stopping triggered.")
        break
