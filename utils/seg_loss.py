import torch
import torch.nn as nn


class OhemCELoss(nn.Module):
    def __init__(self, thresh=0.7, n_min=16383, ignore_lb=255):
        super().__init__()
        self.register_buffer("thresh", -torch.log(torch.tensor(float(thresh))))
        self.n_min = int(n_min)
        self.criteria = nn.CrossEntropyLoss(ignore_index=ignore_lb, reduction="none")

    def forward(self, logits, labels):
        loss = self.criteria(logits, labels).reshape(-1)
        if loss.numel() == 0:
            return logits.sum() * 0.0
        loss, _ = torch.sort(loss, descending=True)
        n_min = min(max(1, self.n_min), loss.numel())
        thresh = self.thresh.to(loss.device)
        selected = loss[loss > thresh] if loss[n_min - 1] > thresh else loss[:n_min]
        return (selected if selected.numel() else loss[:n_min]).mean()
