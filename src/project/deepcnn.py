import torch
import torch.nn as nn
import torch.nn.functional as F



class DnCNN(nn.Module):
    def __init__(self, input_dim:int, depth:int):
        super().__init__()

        # conv + relu
        first_conv_layer = [
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        ]
        # for d in range(depth):
        #   conv + BN + relu
        depth_layers = [
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        ] * depth
        # final conv layer
        # conv
        final_conv = [nn.Conv2d(64, input_dim, kernel_size=3, padding=1)]
        # output (same dimension as input)
        self.model = nn.Sequential(
            *first_conv_layer,
            *depth_layers,
            *final_conv
        )

    def forward(self, x):
        # F.mse_loss()
        return self.model(x)

"""
We initialize the weights by the method in [34] and use SGD with
weight decay of 0.0001, a momentum of 0.9 and a mini-batch
size of 128. We train 50 epochs for our DnCNN models. The
learning rate was decayed exponentially from 1e − 1 to 1e − 4
for the 50 epochs.
"""


def train_dncnn(
        model, 
        training_loader, 
        validation_loader, 
        num_epochs,
        optimizer_name, 
        lr, 
        weight_decay, 
        momentum
    ):
    """
    Parameters:
    ----------------
    model:torch.nn.Module
        Model to be trained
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
    
    Returns:
    -------------------
    output:tuple(model,train_loss,val_loss)
        Trained model, training and validation loss for each epoch
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    criterion = nn.MSELoss()
    if optimizer_name.lower() == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=momentum)
    elif optimizer_name.lower == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise NameError(f"Optimizer {optimizer_name} is not supported")

    train_loss = [None]*num_epochs
    val_loss = [None]*num_epochs

    for epoch in range(num_epochs):
        
        model.train()
        #training loop
        for noisy, gt in training_loader:
            noisy, gt = noisy.to(device), gt.to(device)
            optimizer.zero_grad()
            loss = criterion(
                model(noisy), gt
            )
            loss.backward()
            optimizer.step()
            train_loss[epoch] = loss.detach().cpu().numpy()
        # validation loop
        model.eval()

        for noisy, gt in validation_loader:
            noisy, gt = noisy.to(device), gt.to(device)
            
            pred = model(noisy)
            loss = criterion(
                pred, gt
            )
            val_loss[epoch] = loss.detach().cpu().numpy()

        print(
            f"Epoch {epoch+1}: Train MSE loss: {train_loss[epoch]:.4f} Val MSE loss: {val_loss[epoch]:.4f}"
        )
        # end epoch
    
    # end training
    return model, train_loss, val_loss