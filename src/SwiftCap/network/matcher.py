from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..coordinates import PhotoGrid


class Matcher(nn.Module):
    """Refine each view's RDF UV-to-photo map with local cross-attention."""

    PHOTO_SIZE = PhotoGrid.SIZE
    STEP_PIXELS = 4

    def __init__(self, radius=4, chunk_size=1024):
        super().__init__()
        self.chunk_size = chunk_size
        axis = torch.arange(-radius, radius + 1) * self.STEP_PIXELS
        dy, dx = torch.meshgrid(axis, axis, indexing="ij")
        offsets = torch.stack((dx.flatten(), dy.flatten()), dim=-1)
        self.register_buffer("offsets", offsets / self.PHOTO_SIZE, persistent=False)

    def match_window(self, query, key_value, seeds, mask):
        candidates = (seeds[:, None] + self.offsets)[None]
        grid = PhotoGrid.from_xy(candidates)
        supported = PhotoGrid.face_support(mask, candidates, grid)[0]
        valid = supported.any(dim=1)

        sampled = PhotoGrid.sample(key_value, grid)[0].movedim(0, -1)
        key_channels = query.shape[-1]
        candidate_keys = sampled[..., :key_channels].contiguous().unsqueeze(1)
        candidate_values = sampled[..., key_channels:]
        query = query[:, None, None, :]
        # Read out photo displacement with the same weights as the value features.
        offsets = self.offsets.to(candidate_values).expand(len(seeds), -1, -1)
        candidate_values = torch.cat((candidate_values, offsets), dim=-1).unsqueeze(1)

        # Avoid all-masked softmax rows, then zero those results below.
        attention_mask = (supported | ~valid[:, None])[:, None, None, :]
        features = F.scaled_dot_product_attention(
            query, candidate_keys, candidate_values, attn_mask=attention_mask
        )[:, 0, 0]
        return features * valid[:, None], valid

    def match_view(self, query, key, value, seeds, active, face_mask):
        active_seeds = seeds.movedim(0, -1)[active]
        matches = value.new_zeros((*active.shape, value.shape[0] + 2))
        valid = torch.zeros_like(active)

        if active_seeds.numel():
            key_value = torch.cat((key, value), dim=0)[None]
            mask = face_mask[None]
            active_queries = query.movedim(0, -1)[active]
            query_chunks = active_queries.split(self.chunk_size)
            seed_chunks = active_seeds.split(self.chunk_size)

            match_window = self.match_window
            if torch.is_grad_enabled():
                match_window = partial(checkpoint, match_window, use_reentrant=False)

            matched_values = []
            matched_valid = []
            for queries, centers in zip(query_chunks, seed_chunks):
                matched, supported = match_window(queries, key_value, centers, mask)
                matched_values.append(matched)
                matched_valid.append(supported)

            matches[active] = torch.cat(matched_values).to(matches.dtype)
            valid[active] = torch.cat(matched_valid)

        return matches.movedim(-1, 0), valid.unsqueeze(0)

    def forward(self, query, keys, values, canonical_coordinates, uv_valid, face_mask):
        """Return 512×512 UV features, validity, and photo XY divided by 512."""
        query = query[0]
        face_mask = face_mask.float()
        coarse_size = query.shape[-2:]
        full_size = uv_valid.shape
        seed_valid = uv_valid & canonical_coordinates.ne(0).any(dim=1)
        # Sample RDF at the same UV centers as Q, with all four source texels valid.
        seeds = F.interpolate(
            canonical_coordinates, size=coarse_size, mode="bilinear", align_corners=False
        )
        active = F.interpolate(
            seed_valid[:, None].float(),
            size=coarse_size,
            mode="bilinear",
            align_corners=False,
        )[:, 0].eq(1)

        all_matches = []
        all_valid = []
        for key, value, seed, valid_seed, mask in zip(
            keys, values, seeds, active, face_mask
        ):
            matches, valid = self.match_view(query, key, value, seed, valid_seed, mask)
            all_matches.append(matches)
            all_valid.append(valid)

        # Upsample only valid matches, then apply the displacement to dense RDF.
        weights = F.interpolate(
            torch.stack(all_valid).float(),
            size=full_size,
            mode="bilinear",
            align_corners=False,
        )
        matches = F.interpolate(
            torch.stack(all_matches), size=full_size, mode="bilinear", align_corners=False
        )
        # Reuse the full-resolution buffer for the weighted interpolation.
        matches = matches.to(torch.promote_types(matches.dtype, weights.dtype))
        matches.div_(weights.clamp_min(1e-6))
        coordinates = canonical_coordinates + matches[:, -2:]
        photo_xy = coordinates.movedim(1, -1)
        supported = PhotoGrid.face_support(
            face_mask, photo_xy, PhotoGrid.from_xy(photo_xy)
        )
        valid = ((weights[:, 0] > 0) & seed_valid & supported)[:, None]
        return matches[:, :-2] * valid, valid, coordinates * valid
