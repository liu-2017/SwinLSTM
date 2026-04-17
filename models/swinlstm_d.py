"""SwinLSTM-D model implementation."""

import torch
import torch.nn as nn

from modules.common import (
    PatchEmbed,
    PatchInflated,
    PatchMerging,
    PatchExpanding,
    SwinTransformerBlock,
)


class SwinTransformer(nn.Module):
    """Stack of SwinTransformerBlocks for SwinLSTM-D.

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
        flag: Flag for drop path ordering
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
        flag=None,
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
                    drop_path=drop_path[depth - i - 1] if (flag == 0) else drop_path[i],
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
    """SwinLSTM Cell for SwinLSTM-D.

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
        flag: Flag for drop path ordering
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
        flag=None,
    ):
        super().__init__()
        self.Swin = SwinTransformer(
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
            flag=flag,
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


class DownSample(nn.Module):
    """Downsampling path for SwinLSTM-D.

    Args:
        img_size: Input image size
        patch_size: Patch size
        in_chans: Number of input image channels
        embed_dim: Patch embedding dimension
        depths_downsample: Depths for downsampling layers
        num_heads: Number of attention heads
        window_size: Window size
        mlp_ratio: MLP hidden dimension ratio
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
        depths_downsample,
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
        self.num_layers = len(depths_downsample)
        self.embed_dim = embed_dim
        self.mlp_ratio = mlp_ratio
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim
        )
        patches_resolution = self.patch_embed.patches_resolution

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths_downsample))]

        self.layers = nn.ModuleList()
        self.downsample = nn.ModuleList()

        for i_layer in range(self.num_layers):
            downsample = PatchMerging(
                input_resolution=(
                    patches_resolution[0] // (2**i_layer),
                    patches_resolution[1] // (2**i_layer),
                ),
                dim=int(embed_dim * 2**i_layer),
            )

            layer = SwinLSTMCell(
                dim=int(embed_dim * 2**i_layer),
                input_resolution=(
                    patches_resolution[0] // (2**i_layer),
                    patches_resolution[1] // (2**i_layer),
                ),
                depth=depths_downsample[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[
                    sum(depths_downsample[:i_layer]) : sum(depths_downsample[: i_layer + 1])
                ],
                norm_layer=norm_layer,
            )

            self.layers.append(layer)
            self.downsample.append(downsample)

    def forward(self, x, y):
        x = self.patch_embed(x)
        hidden_states_down = []

        for index, layer in enumerate(self.layers):
            x, hidden_state = layer(x, y[index])
            x = self.downsample[index](x)
            hidden_states_down.append(hidden_state)

        return hidden_states_down, x


class UpSample(nn.Module):
    """Upsampling path for SwinLSTM-D.

    Args:
        img_size: Input image size
        patch_size: Patch size
        in_chans: Number of input image channels
        embed_dim: Patch embedding dimension
        depths_upsample: Depths for upsampling layers
        num_heads: Number of attention heads
        window_size: Window size
        mlp_ratio: MLP hidden dimension ratio
        qkv_bias: If True, add learnable bias to query, key, value
        qk_scale: Override default qk scale if set
        drop_rate: Dropout rate
        attn_drop_rate: Attention dropout rate
        drop_path_rate: Stochastic depth rate
        norm_layer: Normalization layer
        flag: Flag for drop path ordering
    """

    def __init__(
        self,
        img_size,
        patch_size,
        in_chans,
        embed_dim,
        depths_upsample,
        num_heads,
        window_size,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        norm_layer=nn.LayerNorm,
        flag=0,
    ):
        super().__init__()
        self.img_size = img_size
        self.num_layers = len(depths_upsample)
        self.embed_dim = embed_dim
        self.mlp_ratio = mlp_ratio
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim
        )
        patches_resolution = self.patch_embed.patches_resolution
        self.Unembed = PatchInflated(
            in_chans=in_chans, embed_dim=embed_dim, input_resolution=patches_resolution
        )

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths_upsample))]

        self.layers = nn.ModuleList()
        self.upsample = nn.ModuleList()

        for i_layer in range(self.num_layers):
            resolution1 = patches_resolution[0] // (2 ** (self.num_layers - i_layer))
            resolution2 = patches_resolution[1] // (2 ** (self.num_layers - i_layer))
            dimension = int(embed_dim * 2 ** (self.num_layers - i_layer))
            upsample = PatchExpanding(
                input_resolution=(resolution1, resolution2), dim=dimension
            )

            layer = SwinLSTMCell(
                dim=dimension,
                input_resolution=(resolution1, resolution2),
                depth=depths_upsample[self.num_layers - 1 - i_layer],
                num_heads=num_heads[self.num_layers - 1 - i_layer],
                window_size=window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[
                    sum(depths_upsample[: (self.num_layers - 1 - i_layer)]) : sum(
                        depths_upsample[: (self.num_layers - 1 - i_layer) + 1]
                    )
                ],
                norm_layer=norm_layer,
                flag=flag,
            )

            self.layers.append(layer)
            self.upsample.append(upsample)

    def forward(self, x, y):
        hidden_states_up = []

        for index, layer in enumerate(self.layers):
            x, hidden_state = layer(x, y[index])
            x = self.upsample[index](x)
            hidden_states_up.append(hidden_state)

        x = torch.sigmoid(self.Unembed(x))
        return hidden_states_up, x


class SwinLSTM(nn.Module):
    """SwinLSTM-D model for spatiotemporal prediction.

    Args:
        img_size: Input image size
        patch_size: Patch size
        in_chans: Number of input image channels
        embed_dim: Patch embedding dimension
        depths_downsample: Depths for downsampling layers
        depths_upsample: Depths for upsampling layers
        num_heads: Number of attention heads
        window_size: Window size
    """

    def __init__(
        self,
        img_size,
        patch_size,
        in_chans,
        embed_dim,
        depths_downsample,
        depths_upsample,
        num_heads,
        window_size,
    ):
        super().__init__()
        self.Downsample = DownSample(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depths_downsample=depths_downsample,
            num_heads=num_heads,
            window_size=window_size,
        )

        self.Upsample = UpSample(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depths_upsample=depths_upsample,
            num_heads=num_heads,
            window_size=window_size,
        )

    def forward(self, input, states_down, states_up):
        states_down, x = self.Downsample(input, states_down)
        states_up, output = self.Upsample(x, states_up)
        return output, states_down, states_up
