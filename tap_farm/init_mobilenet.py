import torch
import torchvision

model = torchvision.models.mobilenet_v3_small()
torch.save({
    'model': model,
    'train_args': {'task': 'detect'},
}, 'models/mobilenetv3_untrained.pt')