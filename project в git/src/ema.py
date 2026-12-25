import copy

import torch


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        msd = model.state_dict()
        ssd = self.shadow.state_dict()
        for k, v in ssd.items():
            if k not in msd:
                continue
            m = msd[k].detach()
            if torch.is_floating_point(v):
                v.copy_(v * self.decay + m * (1.0 - self.decay))
            else:
                v.copy_(m)

    def state_dict(self):
        return self.shadow.state_dict()

    def load_state_dict(self, state_dict):
        self.shadow.load_state_dict(state_dict)

    def to(self, device):
        self.shadow.to(device)
        return self
