"""
SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers
Paper: https://arxiv.org/abs/2105.15203

Lightweight and efficient transformer-based segmentation model.
Uses hierarchical transformer encoder and lightweight MLP decoder.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class DWConv(nn.Module):
    """Depthwise Convolution"""
    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class Mlp(nn.Module):
    """MLP with Depthwise Convolution"""
    def __init__(self, in_features: int, hidden_features: int = None, out_features: int = None, drop: float = 0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    """Efficient Multi-head Self-Attention with reduction"""
    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False, 
                 attn_drop: float = 0., proj_drop: float = 0., sr_ratio: int = 1):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        if self.sr_ratio > 1:
            x_ = x.permute(0, 2, 1).reshape(B, C, H, W)
            x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
            x_ = self.norm(x_)
            kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        else:
            kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class Block(nn.Module):
    """Transformer Block with efficient attention"""
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4., qkv_bias: bool = False,
                 drop: float = 0., attn_drop: float = 0., sr_ratio: int = 1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, 
                             attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), H, W)
        x = x + self.mlp(self.norm2(x), H, W)
        return x


class OverlapPatchEmbed(nn.Module):
    """Overlapping Patch Embedding"""
    def __init__(self, img_size: int = 224, patch_size: int = 7, stride: int = 4,
                 in_chans: int = 3, embed_dim: int = 768):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, 
                             stride=stride, padding=patch_size // 2)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W


class MixVisionTransformer(nn.Module):
    """Mix Vision Transformer (MiT) backbone"""
    def __init__(self, img_size: int = 512, in_chans: int = 3, num_classes: int = 1,
                 embed_dims: List[int] = [64, 128, 256, 512],
                 num_heads: List[int] = [1, 2, 4, 8],
                 mlp_ratios: List[int] = [4, 4, 4, 4],
                 qkv_bias: bool = False, drop_rate: float = 0., attn_drop_rate: float = 0.,
                 depths: List[int] = [3, 4, 6, 3],
                 sr_ratios: List[int] = [8, 4, 2, 1]):
        super().__init__()
        self.num_classes = num_classes
        self.depths = depths

        # Patch embeddings
        self.patch_embed1 = OverlapPatchEmbed(img_size=img_size, patch_size=7, stride=4,
                                              in_chans=in_chans, embed_dim=embed_dims[0])
        self.patch_embed2 = OverlapPatchEmbed(img_size=img_size // 4, patch_size=3, stride=2,
                                              in_chans=embed_dims[0], embed_dim=embed_dims[1])
        self.patch_embed3 = OverlapPatchEmbed(img_size=img_size // 8, patch_size=3, stride=2,
                                              in_chans=embed_dims[1], embed_dim=embed_dims[2])
        self.patch_embed4 = OverlapPatchEmbed(img_size=img_size // 16, patch_size=3, stride=2,
                                              in_chans=embed_dims[2], embed_dim=embed_dims[3])

        # Transformer encoder
        self.block1 = nn.ModuleList([Block(
            dim=embed_dims[0], num_heads=num_heads[0], mlp_ratio=mlp_ratios[0], qkv_bias=qkv_bias,
            drop=drop_rate, attn_drop=attn_drop_rate, sr_ratio=sr_ratios[0])
            for _ in range(depths[0])])
        self.norm1 = nn.LayerNorm(embed_dims[0])

        self.block2 = nn.ModuleList([Block(
            dim=embed_dims[1], num_heads=num_heads[1], mlp_ratio=mlp_ratios[1], qkv_bias=qkv_bias,
            drop=drop_rate, attn_drop=attn_drop_rate, sr_ratio=sr_ratios[1])
            for _ in range(depths[1])])
        self.norm2 = nn.LayerNorm(embed_dims[1])

        self.block3 = nn.ModuleList([Block(
            dim=embed_dims[2], num_heads=num_heads[2], mlp_ratio=mlp_ratios[2], qkv_bias=qkv_bias,
            drop=drop_rate, attn_drop=attn_drop_rate, sr_ratio=sr_ratios[2])
            for _ in range(depths[2])])
        self.norm3 = nn.LayerNorm(embed_dims[2])

        self.block4 = nn.ModuleList([Block(
            dim=embed_dims[3], num_heads=num_heads[3], mlp_ratio=mlp_ratios[3], qkv_bias=qkv_bias,
            drop=drop_rate, attn_drop=attn_drop_rate, sr_ratio=sr_ratios[3])
            for _ in range(depths[3])])
        self.norm4 = nn.LayerNorm(embed_dims[3])

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        B = x.shape[0]
        outs = []

        # Stage 1
        x, H, W = self.patch_embed1(x)
        for blk in self.block1:
            x = blk(x, H, W)
        x = self.norm1(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(x)

        # Stage 2
        x, H, W = self.patch_embed2(x)
        for blk in self.block2:
            x = blk(x, H, W)
        x = self.norm2(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(x)

        # Stage 3
        x, H, W = self.patch_embed3(x)
        for blk in self.block3:
            x = blk(x, H, W)
        x = self.norm3(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(x)

        # Stage 4
        x, H, W = self.patch_embed4(x)
        for blk in self.block4:
            x = blk(x, H, W)
        x = self.norm4(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(x)

        return outs


class MLPDecoder(nn.Module):
    """Lightweight All-MLP Decoder"""
    def __init__(self, in_channels: List[int], embedding_dim: int = 256, num_classes: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes

        # MLP layers for each feature scale
        self.linear_c4 = nn.Conv2d(in_channels[3], embedding_dim, 1)
        self.linear_c3 = nn.Conv2d(in_channels[2], embedding_dim, 1)
        self.linear_c2 = nn.Conv2d(in_channels[1], embedding_dim, 1)
        self.linear_c1 = nn.Conv2d(in_channels[0], embedding_dim, 1)

        # Fusion layer
        self.linear_fuse = nn.Sequential(
            nn.Conv2d(embedding_dim * 4, embedding_dim, 1, bias=False),
            nn.BatchNorm2d(embedding_dim),
            nn.ReLU(inplace=True)
        )

        # Final classifier
        self.linear_pred = nn.Conv2d(embedding_dim, num_classes, 1)

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        c1, c2, c3, c4 = inputs

        # Get target size (1/4 of input)
        n, _, h, w = c1.shape

        # Project all features to same channel dimension
        _c4 = self.linear_c4(c4)
        _c4 = F.interpolate(_c4, size=(h, w), mode='bilinear', align_corners=False)

        _c3 = self.linear_c3(c3)
        _c3 = F.interpolate(_c3, size=(h, w), mode='bilinear', align_corners=False)

        _c2 = self.linear_c2(c2)
        _c2 = F.interpolate(_c2, size=(h, w), mode='bilinear', align_corners=False)

        _c1 = self.linear_c1(c1)

        # Concatenate and fuse
        _c = torch.cat([_c4, _c3, _c2, _c1], dim=1)
        _c = self.linear_fuse(_c)

        # Final prediction
        x = self.linear_pred(_c)
        
        # Upsample to original size
        x = F.interpolate(x, size=(h * 4, w * 4), mode='bilinear', align_corners=False)

        return x


class SegFormer(nn.Module):
    """
    SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers
    
    Args:
        img_size: Input image size
        in_channels: Number of input channels (3 for RGB)
        out_channels: Number of output channels (1 for binary segmentation)
        variant: Model variant ('b0', 'b1', 'b2', 'b3', 'b4', 'b5')
    """
    def __init__(self, img_size: int = 512, in_channels: int = 3, out_channels: int = 1,
                 variant: str = 'b2'):
        super().__init__()
        
        # Model configurations for different variants
        configs = {
            'b0': {'embed_dims': [32, 64, 160, 256], 'depths': [2, 2, 2, 2]},
            'b1': {'embed_dims': [64, 128, 320, 512], 'depths': [2, 2, 2, 2]},
            'b2': {'embed_dims': [64, 128, 320, 512], 'depths': [3, 4, 6, 3]},
            'b3': {'embed_dims': [64, 128, 320, 512], 'depths': [3, 4, 18, 3]},
            'b4': {'embed_dims': [64, 128, 320, 512], 'depths': [3, 8, 27, 3]},
            'b5': {'embed_dims': [64, 128, 320, 512], 'depths': [3, 6, 40, 3]},
        }
        
        config = configs[variant]
        embed_dims = config['embed_dims']
        depths = config['depths']
        
        self.variant = variant
        self.img_size = img_size
        
        # Encoder
        self.backbone = MixVisionTransformer(
            img_size=img_size,
            in_chans=in_channels,
            embed_dims=embed_dims,
            num_heads=[1, 2, 5, 8],
            mlp_ratios=[4, 4, 4, 4],
            qkv_bias=True,
            depths=depths,
            sr_ratios=[8, 4, 2, 1],
            drop_rate=0.0,
            attn_drop_rate=0.0
        )
        
        # Decoder
        self.decode_head = MLPDecoder(
            in_channels=embed_dims,
            embedding_dim=256,
            num_classes=out_channels
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encode
        features = self.backbone(x)
        
        # Decode
        out = self.decode_head(features)
        
        return out

    def get_num_params(self) -> int:
        """Get total number of parameters"""
        return sum(p.numel() for p in self.parameters())

    def get_trainable_params(self) -> int:
        """Get number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def get_segformer(img_size: int = 512, in_channels: int = 3, out_channels: int = 1,
                  variant: str = 'b2') -> SegFormer:
    """
    Factory function to create SegFormer model
    
    Args:
        img_size: Input image size
        in_channels: Number of input channels
        out_channels: Number of output channels
        variant: Model variant ('b0' to 'b5')
            - b0: Lightweight (3.7M params)
            - b1: Small (13.7M params)
            - b2: Medium (27.4M params) - Default, good balance
            - b3: Large (47.3M params)
            - b4: XLarge (64.1M params)
            - b5: XXLarge (84.7M params)
    
    Returns:
        SegFormer model
    """
    model = SegFormer(
        img_size=img_size,
        in_channels=in_channels,
        out_channels=out_channels,
        variant=variant
    )
    
    print(f"SegFormer-{variant.upper()} created:")
    print(f"  Total parameters: {model.get_num_params():,}")
    print(f"  Trainable parameters: {model.get_trainable_params():,}")
    
    return model


if __name__ == "__main__":
    # Test the model
    print("Testing SegFormer models...")
    
    for variant in ['b0', 'b1', 'b2']:
        print(f"\n{'='*60}")
        model = get_segformer(img_size=512, variant=variant)
        
        x = torch.randn(2, 3, 512, 512)
        with torch.no_grad():
            y = model(x)
        
        print(f"  Input shape: {x.shape}")
        print(f"  Output shape: {y.shape}")
        assert y.shape == (2, 1, 512, 512), f"Output shape mismatch: {y.shape}"
        print("  ✓ Model test passed!")
