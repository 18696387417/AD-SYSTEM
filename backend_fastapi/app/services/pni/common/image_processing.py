import copy
import numpy as np
import torch
import torch.nn.functional as F


class ForwardHook:
    def __init__(self, hook_dict, layer_name: str, last_layer_to_extract: str):
        self.hook_dict = hook_dict
        self.layer_name = layer_name
        self.raise_exception_to_break = copy.deepcopy(layer_name == last_layer_to_extract)

    def __call__(self, module, inputs, output):
        self.hook_dict[self.layer_name] = output
        if self.raise_exception_to_break:
            raise LastLayerToExtractReachedException()
        return None


class LastLayerToExtractReachedException(Exception):
    """
    Sentinel exception to stop backbone forward once the last feature layer is collected.
    """


class PatchMaker:
    def __init__(self, patchsize: int, stride: int | None = None):
        self.patchsize = patchsize
        self.stride = stride or 1

    def patchify(self, features: torch.Tensor, return_spatial_info: bool = False):
        padding = int((self.patchsize - 1) / 2)
        unfolder = torch.nn.Unfold(
            kernel_size=self.patchsize,
            stride=self.stride,
            padding=padding,
            dilation=1,
        )
        unfolded = unfolder(features)
        num_patches = []
        for dim in features.shape[-2:]:
            n_patches = (dim + 2 * padding - (self.patchsize - 1) - 1) / self.stride + 1
            num_patches.append(int(n_patches))
        unfolded = unfolded.reshape(*features.shape[:2], self.patchsize, self.patchsize, -1)
        unfolded = unfolded.permute(0, 4, 1, 2, 3)
        if return_spatial_info:
            return unfolded, num_patches
        return unfolded

    def unpatch_scores(self, scores: torch.Tensor, batchsize: int):
        return scores.reshape(batchsize, -1, *scores.shape[1:])

    def score(self, scores):
        was_numpy = False
        if isinstance(scores, np.ndarray):
            was_numpy = True
            scores = torch.from_numpy(scores)
        while scores.ndim > 1:
            scores = torch.max(scores, dim=-1).values
        if was_numpy:
            return scores.numpy()
        return scores
