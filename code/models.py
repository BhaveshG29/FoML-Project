import torch as t
from torch import nn

# ========= FNNs ===========

class small_FNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=784, out_features=64, bias=True),
            nn.ReLU(),
            nn.Linear(in_features=64, out_features=10, bias=True)
            )

    def forward(self, x:t.Tensor) -> t.Tensor:
        return self.net(x)

class medium_FNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=784, out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=64), 
            nn.ReLU(),
            nn.Linear(in_features=64, out_features=10)
            )

    def forward(self, x:t.Tensor) -> t.Tensor:
        return self.net(x)

class large_FNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
       
        self.net1 = medium_FNN()
        self.net2 = small_FNN()
        self.gate = nn.GELU()
        self.out = nn.Linear(in_features=10, out_features=10, bias=True)

    def forward(self, x:t.Tensor) -> t.Tensor:
        x = self.gate(self.net1(x)) * self.net2(x)
        return self.out(x)


# ========= CNNs ===========

class small_CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=32, kernel_size=3, stride=1)
        )
        
        self.gap = nn.AdaptiveAvgPool2d(output_size=10)

        self.out = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=3200, out_features=10, bias=True),
        )

    def forward(self, x: t.Tensor) -> t.Tensor:
        x = self.conv_block(x)
        # print(x.shape)
        
        x = self.gap(x)
        # print(x.shape)
        
        return self.out(x)


class medium_CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1),
            nn.BatchNorm2d(num_features=16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=1),
    
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1),
            nn.BatchNorm2d(num_features=32),
            nn.ReLU(),
                   )

        self.conv_block2 = nn.Sequential(
                    nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1),
                    nn.BatchNorm2d(num_features=64),
                    nn.ReLU(),
                    nn.MaxPool2d(kernel_size=2, stride=1),
                            
                    nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=2),
                    nn.ReLU()
                )

        
        self.gap = nn.AdaptiveAvgPool2d(output_size=1)

        self.out = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=128, out_features=10, bias=True),
        )

    def forward(self, x: t.Tensor) -> t.Tensor:
        x = self.conv_block(x)
        
        x = self.gap(self.conv_block2(x))
        
        return self.out(x)

class large_CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.cnn1 = medium_CNN()
        self.cnn2 = small_CNN()
        
        self.gate = nn.GELU()
        self.out = nn.Linear(in_features=10, out_features=10, bias=True)
        
    def forward(self, x: t.Tensor) -> t.Tensor:
        x = self.gate(self.cnn1(x))*self.cnn2(x) 
        return self.out(x)

def load_model(model_id:int = 1, device: t.device | str = "cpu"):
    match model_id:
        case 1:
            return small_FNN().to(device)
        case 2:
            return medium_FNN().to(device)
        case 3:
            return large_FNN().to(device)
        case 4:
            return small_CNN().to(device)
        case 5:
            return medium_CNN().to(device)
        case 6:
            return large_CNN().to(device)
        case _:
            raise ValueError(f"ERROR! model_id = {model_id} is not available.")

if __name__ == "__main__":
    from torchsummary import summary

    device = "cuda" if t.cuda.is_available() else "cpu"
    model = load_model(model_id=5, device=device)

    summary(model, input_size=(1, 28, 28), device=device)

