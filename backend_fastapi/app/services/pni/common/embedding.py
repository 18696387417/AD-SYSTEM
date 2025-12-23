import torch
from torch.nn import functional as F


def generate_embedding_features(args, features, patch_maker):
    """
    Aggregate intermediate backbone features into patch embeddings.
    """

    features = [features[layer] for layer in args.layer_index]
    features = [patch_maker.patchify(x, return_spatial_info=True) for x in features]

    patch_shapes = [entry[1] for entry in features]
    features = [entry[0] for entry in features]
    ref_num_patches = patch_shapes[0]

    for idx in range(1, len(features)):
        feat = features[idx]
        patch_dims = patch_shapes[idx]

        feat = feat.reshape(feat.shape[0], patch_dims[0], patch_dims[1], *feat.shape[2:])
        feat = feat.permute(0, -3, -2, -1, 1, 2)
        perm_shape = feat.shape
        feat = feat.reshape(-1, *feat.shape[-2:])
        feat = F.interpolate(
            feat.unsqueeze(1),
            size=(ref_num_patches[0], ref_num_patches[1]),
            mode="bilinear",
            align_corners=False,
        )
        feat = feat.squeeze(1)
        feat = feat.reshape(*perm_shape[:-2], ref_num_patches[0], ref_num_patches[1])
        feat = feat.permute(0, -2, -1, 1, 2, 3)
        feat = feat.reshape(len(feat), -1, *feat.shape[-3:])
        features[idx] = feat

    features = [feature.reshape(-1, *feature.shape[-3:]) for feature in features]

    pooled = []
    for feature in features:
        pooled.append(F.adaptive_avg_pool1d(feature.reshape(len(feature), 1, -1), args.pretrain_embed_dimension).squeeze(1))
    features = torch.stack(pooled, dim=1)

    features = features.reshape(len(features), 1, -1)
    features = F.adaptive_avg_pool1d(features, args.target_embed_dimension)
    features = features.reshape(len(features), -1)

    return features, ref_num_patches
