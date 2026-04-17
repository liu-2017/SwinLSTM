"""SwinLSTM-B model implementation."""

import torch
import torch.nn as nn

from modules.common import (
    PatchEmbed,
    PatchInflated,
    SwinTransformerBlock,
)


class SwinTransformerBlocks(nn.Module):
    """Stack of SwinTransformerBlocks for SwinLSTM-B.

    Args:
        dim: Number of input channels
        input_resolution: Input resolution (H, W)
        depth: Number of layers
        num_heads: Number of attention heads
        window_size: Window size
        mlp_ratio: MLP hidden dimension ratio
        qkv_bias: If True, add learnable bias to query, key, value
        qk_scale: Override default qk scale if set
        drop: Dropout rate
        attn_drop: Attention dropout rate
        drop_path: Stochastic depth rate
        norm_layer: Normalization layer
    """

    def __init__(
        self,
        dim,
        input_resolution,
        depth,
        num_heads,
        window_size,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                SwinTransformerBlock(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path,
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )

    def forward(self, xt, hx):
        outputs = []

        for index, layer in enumerate(self.layers):
            if index == 0:
                x = layer(xt, hx)
                outputs.append(x)
            else:
                if index % 2 == 0:
                    x = layer(outputs[-1], xt)
                    outputs.append(x)
                if index % 2 == 1:
                    x = layer(outputs[-1], None)
                    outputs.append(x)

        return outputs[-1]


class SwinLSTMCell(nn.Module):
    """SwinLSTM Cell for SwinLSTM-B.

    Args:
        dim: Number of input channels
        input_resolution: Input resolution (H, W)
        num_heads: Number of attention heads
        window_size: Window size
        depth: Number of layers
        mlp_ratio: MLP hidden dimension ratio
        qkv_bias: If True, add learnable bias to query, key, value
        qk_scale: Override default qk scale if set
        drop: Dropout rate
        attn_drop: Attention dropout rate
        drop_path: Stochastic depth rate
        norm_layer: Normalization layer
    """

    def __init__(
        self,
        dim,
        input_resolution,
        num_heads,
        window_size,
        depth,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.Swin = SwinTransformerBlocks(
            dim=dim,
            input_resolution=input_resolution,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop=drop,
            attn_drop=attn_drop,
            drop_path=drop_path,
            norm_layer=norm_layer,
        )

    def forward(self, xt, hidden_states):
        if hidden_states is None:
            B, L, C = xt.shape
            hx = torch.zeros(B, L, C).to(xt.device)
            cx = torch.zeros(B, L, C).to(xt.device)
        else:
            hx, cx = hidden_states

        Ft = self.Swin(xt, hx)

        gate = torch.sigmoid(Ft)
        cell = torch.tanh(Ft)

        cy = gate * (cx + cell)
        hy = gate * torch.tanh(cy)
        hx = hy
        cx = cy

        return hx, (hx, cx)


class STconvert(nn.Module):
    """Spatiotemporal converter for SwinLSTM-B.

    Args:
        img_size: Input image size
        patch_size: Patch size
        in_chans: Number of input image channels
        embed_dim: Patch embedding dimension
        depths: Depth of Swin Transformer layer
        num_heads: Number of attention heads in different layers
        window_size: Window size
        mlp_ratio: Ratio of mlp hidden dim to embedding dim
        qkv_bias: If True, add learnable bias to query, key, value
        qk_scale: Override default qk scale if set
        drop_rate: Dropout rate
        attn_drop_rate: Attention dropout rate
        drop_path_rate: Stochastic depth rate
        norm_layer: Normalization layer
    """

    def __init__(
        self,
        img_size,
        patch_size,
        in_chans,
        embed_dim,
        depths,
        num_heads,
        window_size,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.mlp_ratio = mlp_ratio
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim
        )
        patches_resolution = self.patch_embed.patches_resolution

        self.PatchInflated = PatchInflated(
            in_chans=in_chans, embed_dim=embed_dim, input_resolution=patches_resolution
        )
        self.layers = nn.ModuleList()

        for i_layer in range(self.num_layers):
            layer = SwinLSTMCell(
                dim=embed_dim,
                input_resolution=(patches_resolution[0], patches_resolution[1]),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=drop_path_rate,
                norm_layer=norm_layer,
            )
            self.layers.append(layer)

    def forward(self, x, h):
        x = self.patch_embed(x)
        hidden_states = []

        for index, layer in enumerate(self.layers):
            x, hidden_state = layer(x, h[index])
            hidden_states.append(hidden_state)

        x = torch.sigmoid(self.PatchInflated(x))
        return hidden_states, x


class SwinLSTM(nn.Module):
    """SwinLSTM-B model for spatiotemporal prediction.

    Args:
        img_size: Input image size
        patch_size: Patch size
        in_chans: Number of input image channels
        embed_dim: Patch embedding dimension
        depths: Depth of Swin Transformer layer
        num_heads: Number of attention heads in different layers
        window_size: Window size
        drop_rate: Dropout rate
        attn_drop_rate: Attention dropout rate
        drop_path_rate: Stochastic depth rate
    """

    def __init__(
        self,
        img_size,
        patch_size,
        in_chans,
        embed_dim,
        depths,
        num_heads,
        window_size,
        drop_rate,
        attn_drop_rate,
        drop_path_rate,
    ):
        super().__init__()
        self.ST = STconvert(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
        )

    def forward(self, input, states):
        states_next, output = self.ST(input, states)
        return output, states_next
