from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.transforms.functional import InterpolationMode

def mnist_loaders(batch_size=128):
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train = datasets.MNIST(root="./data", train=True, download=True, transform=tf)
    test  = datasets.MNIST(root="./data", train=False, download=True, transform=tf)
    return (DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True),
            DataLoader(test,  batch_size=256, shuffle=False, num_workers=2, pin_memory=True))


def mnist_loaders_rotated(
    batch_size=128,
    train_deg=30.0,          # e.g., ±30° random rotations for train
    normalize=True,
    num_workers=2,
):
    tf_train = [
        transforms.RandomRotation(
            degrees=train_deg,
            interpolation=InterpolationMode.BILINEAR,
            fill=0,          # MNIST background
        ),
        transforms.ToTensor(),
    ]
    tf_test = [transforms.ToTensor()]
    if normalize:
        tf_train += [transforms.Normalize((0.1307,), (0.3081,))]
        tf_test  += [transforms.Normalize((0.1307,), (0.3081,))]

    train = datasets.MNIST("./data", train=True,  download=True, transform=transforms.Compose(tf_train))
    test  = datasets.MNIST("./data", train=False, download=True, transform=transforms.Compose(tf_test))

    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test,  batch_size=256,       shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader            