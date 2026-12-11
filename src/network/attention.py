import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class Matcher(nn.Module):
    PHOTO_SIZE = 512

    def __init__(self, radius=4, chunk_size=16384):
        super().__init__()
        self.chunk_size = chunk_size
        # 在 RDF 初值附近密集采样，默认每轴偏移为 0、±1、±2、±4、±8 像素。
        distances = 2 ** torch.arange(radius)
        axis = torch.cat((-distances.flip(0), torch.zeros(1), distances))
        dy, dx = torch.meshgrid(axis, axis, indexing="ij")
        offsets = torch.stack((dx.flatten(), dy.flatten()), dim=-1)
        self.register_buffer("offsets", offsets / self.PHOTO_SIZE, persistent=False)

    def forward(self, query, keys, values, input_uv, input_mask, uv_valid):
        query = query[0].movedim(0, -1)
        centers = input_uv.movedim(1, -1)
        valid = uv_valid & centers.ne(0).any(dim=-1)

        features, offsets = [], []
        for key, value, xy, mask, active in zip(keys, values, centers, input_mask, valid):
            if self.training:
                matched, offset = checkpoint(
                    self.match_view, query, key, value, xy, mask, active, use_reentrant=False
                )
            else:
                matched, offset = self.match_view(query, key, value, xy, mask, active)
            features.append(matched)
            offsets.append(offset)

        photo_xy = input_uv + torch.stack(offsets)
        photo_xy = photo_xy.masked_fill(~valid[:, None], 0)
        return torch.stack(features), photo_xy, valid[:, None]

    def match_view(self, query, key, value, centers, mask, active):
        key_value_map = torch.cat((key, value), dim=0)[None]
        channels = (key.size(0), value.size(0))
        foreground = mask[None].float()
        features = value.new_zeros((*active.shape, value.size(0)))
        offsets = torch.zeros_like(centers)

        pixels = active.nonzero()
        for chunk in pixels.split(self.chunk_size):
            y, x = chunk.unbind(dim=1)
            grid, allowed = self.window_grid(centers[y, x], foreground)
            sampled = F.grid_sample(key_value_map, grid, align_corners=False)
            candidates = sampled[0].movedim(0, -1)
            keys, values = candidates.split(channels, dim=-1)

            matched, offset = self.cross_attention(query[y, x], keys, values, allowed)
            features[y, x] = matched
            offsets[y, x] = offset
        return features.movedim(-1, 0), offsets.movedim(-1, 0)

    def cross_attention(self, query, keys, values, allowed):
        scores = torch.bmm(query[:, None], keys.transpose(1, 2)).squeeze(1)
        scores = scores / math.sqrt(query.size(-1))
        weights = scores.masked_fill(~allowed, -torch.inf).softmax(dim=1)
        features = torch.bmm(weights[:, None], values).squeeze(1)

        uniform = allowed / allowed.sum(dim=1, keepdim=True)
        movement = (weights - uniform).clamp_min(0)
        offsets = movement @ self.offsets
        return features, offsets

    def window_grid(self, centers, foreground):
        xy = centers[:, None] + self.offsets
        grid = self.photo_grid(xy)[None]
        inside = ((xy >= 0) & (xy <= 1 - 1 / self.PHOTO_SIZE)).all(dim=-1)
        mask = F.grid_sample(foreground, grid, mode="nearest", align_corners=False)
        return grid, inside & mask[0, 0].bool()

    @classmethod
    def photo_grid(cls, xy):
        return 2 * xy - 1 + 1 / cls.PHOTO_SIZE
