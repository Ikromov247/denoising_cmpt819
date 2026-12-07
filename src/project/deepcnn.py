"""
DeepCNN or DnCNN model, based on https://arxiv.org/pdf/1608.03981
The implementation follows all hyperparameters laid out on the paper, 
with the exception of learning rate and depth——I optimize them based on val.

"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
from src.project import metrics

class DnCNN(nn.Module):
    def __init__(self, feature_maps:int, depth:int):
        super().__init__()

        # conv + relu
        first_conv_layer = [
            nn.Conv2d(3, feature_maps, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        ]
        # for d in range(depth):
        #   conv + BN + relu
        depth_layers = []
        for _ in range(depth):
            depth_layers.extend(
            [
                nn.Conv2d(in_channels=feature_maps, out_channels=feature_maps, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(num_features=feature_maps, affine=True),
                nn.ReLU(inplace=True)
            ]
        )
        # final conv layer
        # conv
        final_conv = [nn.Conv2d(feature_maps, 3, kernel_size=3, padding=1)]
        # output (same dimension as input)
        self.model = nn.Sequential(
            *first_conv_layer,
            *depth_layers,
            *final_conv
        )
        for m in self.model.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

    def forward(self, noisy):
        # returns clean 
        noise = self.model(noisy)
        return noisy - noise # clean

"""
We initialize the weights by the method in [34] and use SGD with
weight decay of 0.0001, a momentum of 0.9 and a mini-batch
size of 128. We train 50 epochs for our DnCNN models. The
learning rate was decayed exponentially from 1e − 1 to 1e − 4
for the 50 epochs.
"""


def train_dncnn(
        model:torch.nn.Module, 
        run_id:str,
        run_dir:str,
        training_loader:torch.utils.data.DataLoader, 
        validation_loader:torch.utils.data.DataLoader, 
        num_epochs:int,
        optimizer_name:str, 
        lr:float, 
        weight_decay:float, 
        momentum:float,
        logger,
        early_stop_patience=None
    ):
    """
    Parameters:
    ----------------
    model:torch.nn.Module
        Model to be trained
    run_id:str
        unique uuid4 identifier for the run
    run_dir:str:
        directory to save the weights
    training_loader:torch.utils.data.Dataloader
        Data loader containing training data. should return noisy,gt
    validation_loader:torch.utils.data.Dataloader
        Data loader containing validation data. should return noisy,gt
    num_epochs:int
        Number of times to iterate over the dataset
    optimizer_name:str
        Name of the optimizer to use. Only support SGD and Adam
    lr:float
        Initial learning rate
    weight_decay:float
        Prevent overfitting by setting this value.
    momentum:float
        Hyperparameter to be used with SGD optimizer. Speeds up learning and avoids noisy updates
    early_stop_patience:int|None
        Stop training after this many epochs without val PSNR improvement (None = always run num_epochs).
        The learning rate follows a fixed schedule: divided by 10 at 60% and again at 80% of num_epochs.
    
    Returns:
    -------------------
    output:tuple(model,train_loss,val_loss)
        Trained model, training and validation loss for each epoch
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device {device} is available")
    model.to(device)
    criterion = nn.MSELoss()
    if optimizer_name.lower() == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=momentum)
    elif optimizer_name.lower() == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise NameError(f"Optimizer {optimizer_name} is not supported")

    # fixed step schedule (plateau-based decay reacted to noisy val PSNR and cut the lr far too early)
    milestones = [int(0.6 * num_epochs), int(0.8 * num_epochs)]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)

    train_loss = [0.0]*num_epochs
    val_loss = [0.0]*num_epochs
    run_psnr = [0.0]*num_epochs

    best_psnr = -np.inf
    best_epoch = 0

    epoch = 0
    for epoch in range(num_epochs):
        logger.info(f"Starting epoch {epoch+1} training")
        model.train()
        train_epoch_loss = []
        val_epoch_loss = []
        epoch_psnr = []

        #training loop
        for noisy, gt in tqdm(training_loader, desc=f"Training loop, epoch {epoch+1}", disable=True):
            
            # noisy,gt of shape [batch, w, h, channels]
            # cnn model expects the shape to be [batch, channels, w, h]
            noisy, gt = noisy.to(device), gt.to(device)
            optimizer.zero_grad()
            loss = criterion(
                model(noisy), gt
            )
            loss.backward()
            optimizer.step()
            train_epoch_loss.append(float(loss.detach().cpu().numpy()))
            del noisy, gt
        
        train_loss[epoch] = sum(train_epoch_loss) / len(train_epoch_loss)
        logger.info(f"Training epoch finished with loss {train_loss[epoch]}")
        
        # validation loop
        model.eval()
        with torch.no_grad():
            for noisy, gt in tqdm(validation_loader, desc=f"Validation loop, epoch {epoch+1}", disable=True):
                noisy, gt = noisy.to(device), gt.to(device)
                
                pred = model(noisy)
                loss = criterion(
                    pred, gt
                )
                epoch_psnr.append(
                    metrics.batch_psnr(pred, gt).cpu()
                )
                val_epoch_loss.append(float(loss.detach().cpu().numpy()))
                del noisy, gt, pred

            
            val_loss[epoch] = sum(val_epoch_loss) / len(val_epoch_loss)
            run_psnr[epoch] = float(torch.cat(epoch_psnr).mean().item())
            logger.info(f"Validation epoch finished, with PSNR {run_psnr[epoch]:.6f} and loss {val_loss[epoch]:.6f}")

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_psnr":run_psnr[epoch],
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss[epoch],
                "val_loss": val_loss[epoch],
            }

            torch.save(checkpoint, f"{run_dir}/last_checkpoint.pth")

            if run_psnr[epoch] > best_psnr:
                # best_val = val_loss[epoch]
                best_psnr = run_psnr[epoch]
                best_epoch = epoch
                torch.save(checkpoint, f"{run_dir}/best_checkpoint.pth")

            scheduler.step()
            logger.info(f"Learning rate is now {optimizer.param_groups[0]['lr']:.2e}")

        if early_stop_patience is not None and epoch - best_epoch >= early_stop_patience:
            logger.info(f"No val PSNR improvement for {early_stop_patience} epochs, stopping at epoch {epoch+1}")
            break
            
        # end epoch
    
    # end training
    # return the best-val model, not the last one
    model.load_state_dict(torch.load(f"{run_dir}/best_checkpoint.pth", weights_only=True)["model_state_dict"])
    n = epoch + 1 # epochs actually run (less than num_epochs if stopped early)
    return model, train_loss[:n], val_loss[:n], run_psnr[:n], best_psnr, best_epoch