from torchvision import transforms
import torch

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def Transform(resize, imagesize):
    return transforms.Compose(
        [
            transforms.Resize(resize),
            transforms.CenterCrop(imagesize),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def GT_Transform(resize, imagesize):
    return transforms.Compose(
        [
            transforms.Resize(resize),
            transforms.CenterCrop(imagesize),
            transforms.ToTensor(),
        ]
    )


def INV_Normalize():
    return transforms.Normalize(
        mean=-torch.tensor(IMAGENET_MEAN) / torch.tensor(IMAGENET_STD),
        std=1 / torch.tensor(IMAGENET_STD),
    )
