import time
import torch as t
from torch import optim
from torch.utils.data import DataLoader
from torchvision.datasets import KMNIST, MNIST, FashionMNIST
from torchvision.transforms import ToTensor, Compose, Normalize
from models import *
from torchmetrics import F1Score


def load_dataset(dataset_id:int = 1, root_dir:str = "datasets"):
    match dataset_id:
        case 1:
            transformations = Compose([
                ToTensor(),
                Normalize(mean=0.1307, std=0.3081)
            ])
            return MNIST(root=root_dir, train=True, transform=transformations, download=True), MNIST(root=root_dir, train=False, transform=transformations, download=True)
        case 2:
            transformations = Compose([
                ToTensor(),
                Normalize(mean=0.1918, std=0.3483)
            ])
            return KMNIST(root=root_dir, train=True, download=True, transform=transformations), KMNIST(root=root_dir, train=False, download=True, transform=transformations) 
        case 3:
            transformations = Compose([
                ToTensor(),
                Normalize(mean=0.2860, std=0.3530)
            ])
            return FashionMNIST(root=root_dir, train=True, transform=transformations, download=True), FashionMNIST(root=root_dir, train=False, transform=transformations, download=True)

        case _:
            raise ValueError(f"ERROR! dataset_id={dataset_id} is not available.")

def Accuracy(y_hat: t.Tensor, y:t.Tensor) -> float:
    logits = t.argmax(y_hat, dim=1)
    acc = (logits == y).float().mean()
    return acc.item()


import matplotlib.pyplot as plt
def plot(metric_hist: dict[str, list[float] | float]):
    
    loss_hist = metric_hist["train_loss_hist"]
    test_loss = metric_hist["test_loss"]
    
    acc_hist = metric_hist["train_acc_hist"]
    test_acc = metric_hist["test_acc"]
    
    f1_hist = metric_hist["train_f1_hist"]
    test_f1 = metric_hist["test_f1"]
    

    n = t.arange(len(loss_hist)).numpy()

    fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(20, 10))
    ax1 = ax[0]
    ax2 = ax[1]
    ax3 = ax[2]
    

    # fig.suptitle("Metrics", fontweight="bold", fontsize=25)

    ax1.plot(n, loss_hist, label="Train Loss", c="r")
    ax1.set_title("Cross Entropy Loss", fontsize=18)
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("CE")
    ax1.scatter(n[-1]+1, test_loss, marker="*", label="Test Loss", color="orange", edgecolors="k", s=150)
    ax1.legend()
    ax1.grid(alpha=0.4)

    ax2.plot(n, acc_hist, label="Train Accuracy", c="g")
    ax2.set_title("Accuracy", fontsize=18)
    ax2.set_xlabel("Epochs")
    ax2.set_ylabel("Accuracy")
    ax2.scatter(n[-1]+1, test_acc, marker="*", label="Test Accuracy", color="b", edgecolors="k", s=150)
    ax2.legend()
    ax2.grid(alpha=0.4)

    ax3.plot(n, f1_hist, label="Train F1-Score", c="g")
    ax3.set_title("F1-Score", fontsize=18)
    ax3.set_xlabel("Epochs")
    ax3.set_ylabel("F1-Score")
    ax3.scatter(n[-1]+1, test_f1, marker="*", label="Test F1-Score", color="b", edgecolors="k", s=150)
    ax3.legend()
    ax3.grid(alpha=0.4)

    plt.tight_layout()
    plt.savefig("metrics.png", dpi=300, bbox_inches="tight")
    plt.show()

from dataclasses import dataclass

@dataclass
class TrainConfig:
    model_id:int = 1
    dataset_id:int = 1

    lr:float = 1e-3
    weight_decay:float = 1e-3
    epochs:int = 50

    batch_size:int = 512
    num_workers:int = 8
    pin_memory:bool = True

    dataset_dir:str = "datasets/"
    device: t.device | str = "cpu"

def fit(config: TrainConfig):
    device = config.device
    model = load_model(model_id=config.model_id, device=device)
    
    # Optional compilation of model, if possible.
    try:
        model = t.compile(model)
        print("Model successfully compiled!\n")
    except Exception as e:
        print(f"Could not compile model. Due to {e}")
        print("Continuing without compilation.\n")

    optimizer = optim.SGD(model.parameters(), lr=config.lr, fused=True, weight_decay=config.weight_decay)
    loss_func = nn.CrossEntropyLoss()

    train_dataset, test_dataset = load_dataset(config.dataset_id, root_dir=config.dataset_dir)
    
    g = t.Generator()
    g.manual_seed(1234)
    train_loader = DataLoader(dataset=train_dataset, batch_size=config.batch_size, shuffle=True, pin_memory=config.pin_memory, num_workers=config.num_workers, generator=g)
    test_loader = DataLoader(dataset=test_dataset, batch_size=config.batch_size, shuffle=False, pin_memory=config.pin_memory, num_workers=config.num_workers)
    
    loss_hist = []
    acc_hist = []
    f1_hist = []

    model.train()
    for epoch in range(1, config.epochs+1):
        total_loss = 0.0
        total_acc = 0.0
        f1_metric = F1Score(task="multiclass", num_classes=10, average="macro").to(device)

        for (x, y) in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad(set_to_none=True)

            y_hat = model(x)
            loss = loss_func(y_hat, y)
            
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)
            total_acc += Accuracy(y_hat, y) * x.size(0)
            f1_metric.update(y_hat.detach(), y)

        
        total_loss /= 60_000 # All the Datasets have 60K Training Samples
        total_acc /= 60_000   
        total_f1 = f1_metric.compute().item()
        
        loss_hist.append(total_loss)
        acc_hist.append(total_acc)
        f1_hist.append(total_f1)
        
        if total_acc>0.955: # Early Stopping when 95.5% or more accuracy is Achieved

            print(f"Early Stopping at Epoch: {epoch:2d}")
            print(f"Epoch: {epoch:2d} | Loss: {total_loss:.6f} | Accuracy: {100*total_acc:.2f}% | F1-Score: {100*total_f1:.2f}")
            break 

        if epoch%5 == 0:
            print(f"Epoch: {epoch:2d} | Loss: {total_loss:.6f} | Accuracy: {100*total_acc:.2f}% | F1-Score: {100*total_f1:.2f}")

    model.eval()
    with t.inference_mode():
        test_loss = 0.0
        test_acc = 0.0
        f1_metric = F1Score(task="multiclass", num_classes=10, average="macro").to(device)

        for (x, y) in test_loader:
            x, y = x.to(device), y.to(device)

            y_hat = model(x)
            loss = loss_func(y_hat, y)
        
            test_loss += loss.item() * x.size(0)
            test_acc += Accuracy(y_hat, y) * x.size(0)
            f1_metric.update(y_hat, y)

        test_loss /= 10_000 # All the Datasets have 10K Test Samples
        test_acc /= 10_000
        test_f1 = f1_metric.compute().item()
    
    print("\n")
    print("="*70)
    print(f"\nTrain Loss: {loss_hist[-1]:.6f} | Train Accuracy: {100*acc_hist[-1]:.2f}% | Train F1-Score: {100*f1_hist[-1]:.2f}")
    print(f"Test Loss:  {test_loss:.6f} | Test Accuracy:  {100*test_acc:.2f}% | Test F1-Score:  {100*test_f1:.2f}")
    

    return {
        "train_loss_hist": loss_hist,
        "test_loss": test_loss,
        "train_acc_hist": acc_hist,
        "test_acc": test_acc,
        "train_f1_hist": f1_hist,
        "test_f1": test_f1
         }

if __name__ == "__main__":
    start_time = time.time()

    config = TrainConfig(model_id=1, dataset_id=1, lr=2e-3, weight_decay=1e-3, epochs=100, 
                                        batch_size=512, num_workers=12, pin_memory=True, dataset_dir="datasets/", 
                                        device="cuda" if t.cuda.is_available() else "cpu")

    metric_hist = fit(config=config)
    
    end_time = time.time()
    print(f"Total Time Taken: {end_time-start_time:.3f} seconds")

    plot(metric_hist)
