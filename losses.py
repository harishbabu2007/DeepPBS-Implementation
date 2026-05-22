import torch
    
def mseLoss(output, y, out_mask, y_mask, weight=None, l1=False):
    softmax = torch.nn.functional.softmax
    if weight is None:
        if l1:
            return torch.nn.functional.l1_loss(softmax(output[out_mask], dim=1), y[y_mask])
        else:
            return torch.nn.functional.mse_loss(softmax(output[out_mask], dim=1), y[y_mask])
    else:
        if l1:
            loss = torch.nn.functional.l1_loss(softmax(output[out_mask], dim=1), y[y_mask], reduction='none').sum(dim=1)
        else:
            loss = torch.nn.functional.mse_loss(softmax(output[out_mask], dim=1), y[y_mask], reduction='none').sum(dim=1)
        return (weight * loss).mean()