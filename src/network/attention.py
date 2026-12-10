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

        features = []
        for key, value, xy, mask, active in zip(keys, values, centers, input_mask, valid):
            # 按视角重算局部注意力，避免同时保留所有窗口的 K、V。
            if self.training:
                matched = checkpoint(
                    self.match_view, query, key, value, xy, mask, active, use_reentrant=False
                )
            else:
                matched = self.match_view(query, key, value, xy, mask, active)
            features.append(matched)
        return torch.stack(features), valid[:, None]

    def match_view(self, query, key, value, centers, mask, active):
        key_value = torch.cat((key, value), dim=0)[None]
        foreground = mask[None].float()
        features = value.new_zeros((*active.shape, value.size(0)))

        pixels = active.nonzero()
        for chunk in pixels.split(self.chunk_size):
            y, x = chunk.unbind(dim=1)
            matched = self.cross_attention(query[y, x], key_value, centers[y, x], foreground)
            features[y, x] = matched.to(features.dtype)
        return features.movedim(-1, 0)

    def cross_attention(self, query, key_value, centers, foreground):
        grid, allowed = self.window_grid(centers, foreground)

        sampled = F.grid_sample(key_value, grid, align_corners=False)
        tokens = sampled[0].movedim(0, -1)
        key_dim = query.size(-1)
        value_dim = tokens.size(-1) - key_dim
        key, value = tokens.split((key_dim, value_dim), dim=-1)

        output = F.scaled_dot_product_attention(
            query[:, None], key.contiguous(), value, attn_mask=allowed[:, None]
        )
        return output[:, 0]

    def window_grid(self, centers, foreground):
        xy = centers[:, None] + self.offsets
        grid = (2 * xy - 1 + 1 / self.PHOTO_SIZE)[None]
        inside = ((xy >= 0) & (xy <= 1 - 1 / self.PHOTO_SIZE)).all(dim=-1)
        mask = F.grid_sample(foreground, grid, mode="nearest", align_corners=False)
        return grid, inside & mask[0, 0].bool()
