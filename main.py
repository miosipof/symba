import torch

from src.data import mnist_loaders, mnist_loaders_rotated
from src.models import MNIST_CNN, LinearMNIST, ResNetMNIST
from src.training import train_epoch, evaluate

from src.group import SE2Projector, AffineProjector


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

EPOCHS = 50



def main():
    train_loader, test_loader = mnist_loaders(128)
    # train_loader, test_loader = mnist_loaders_rotated(batch_size=128, train_deg=30.0)  # train with ±30°

    projector = AffineProjector()
    # projector = AffineProjector(weights=[0,0,1.0,0, 0,0,0])  # Tx,Ty,R,Siso,Sani,Hx,Hy)
    # projector = None

    # model = MNIST_CNN(projector=projector, C=4).to(DEVICE)
    # model = LinearMNIST(projector=projector).to(DEVICE)
   
    model = ResNetMNIST(projector=projector).to(DEVICE)
   

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    for epoch in range(0, EPOCHS):


        if projector is not None:
            rho = 0.5 # min(1.0, RHO * (epoch/(( EPOCHS-1)/2) )**1)
            model.proj1.rho = rho
        else:
            rho = 0.0

        tr_acc, tr_loss = train_epoch(model, train_loader, opt, epoch, device=DEVICE)
        te_acc, te_loss = evaluate(model, test_loader, device=DEVICE)
        print(f"Ep {epoch+1:02d} | rho={rho:.2f} | train Accuracy {tr_acc:.8f}, Loss {tr_loss:.8f} | Val Accuracy {te_acc:.8f}, Loss {te_loss:.8f}")
       
       

if __name__ == "__main__":
    main()












