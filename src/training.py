import torch, torch.nn as nn, torch.nn.functional as F


def train_epoch(model, loader, opt, epoch, device="cuda"):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    ce = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        x.requires_grad=True


        logits = model(x)
        loss = ce(logits, y)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        with torch.no_grad():
            pred = logits.argmax(1)
            total += y.size(0)
            correct += (pred == y).sum().item()
            loss_sum += loss.item() * y.size(0)
    return correct/total, loss_sum/total


@torch.no_grad()
def evaluate(model, loader, device="cuda"):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    ce = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = ce(logits, y)
        total += y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        loss_sum += loss.item() * y.size(0)
    return correct/total, loss_sum/total   

