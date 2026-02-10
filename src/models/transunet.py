"""
TransUNet Model Implementation
Combines Vision Transformer (ViT) encoder with U-Net decoder for segmentation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import Optional


class PatchEmbedding(nn.Module):
    """
    Convert image into patches and embed them.
    
    Args:
        img_size: Input image size
        patch_size: Size of each patch
        in_channels: Number of input channels
        embed_dim: Embedding dimension
    """
    
    def __init__(self, img_size=512, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
    
    def forward(self, x):
        """
        Args:
            x: [B, C, H, W]
        Returns:
            [B, n_patches, embed_dim]
        """
        x = self.proj(x)  # [B, embed_dim, H/P, W/P]
        x = x.flatten(2)  # [B, embed_dim, n_patches]
        x = x.transpose(1, 2)  # [B, n_patches, embed_dim]
        return x


class TransformerEncoder(nn.Module):
    """
    Transformer encoder block.
    
    Args:
        embed_dim: Embedding dimension
        num_heads: Number of attention heads
        mlp_ratio: Ratio of MLP hidden dim to embedding dim
        dropout: Dropout rate
    """
    
    def __init__(self, embed_dim=768, num_heads=12, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        """
        Args:
            x: [B, n_patches, embed_dim]
        Returns:
            [B, n_patches, embed_dim]
        """
        # Self-attention with residual
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        
        # MLP with residual
        x = x + self.mlp(self.norm2(x))
        return x


class DecoderBlock(nn.Module):
    """
    Decoder block for upsampling.
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        skip_channels: Number of skip connection channels
    """
    
    def __init__(self, in_channels, out_channels, skip_channels=0):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2
        )
        
        conv_in = out_channels + skip_channels
        self.conv = nn.Sequential(
            nn.Conv2d(conv_in, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x, skip=None):
        """
        Args:
            x: Feature map from previous layer
            skip: Skip connection from encoder
        """
        x = self.upsample(x)
        
        if skip is not None:
            # Handle size mismatch
            diffY = skip.size()[2] - x.size()[2]
            diffX = skip.size()[3] - x.size()[3]
            x = F.pad(x, [diffX // 2, diffX - diffX // 2,
                         diffY // 2, diffY - diffY // 2])
            x = torch.cat([x, skip], dim=1)
        
        x = self.conv(x)
        return x


class TransUNet(nn.Module):
    """
    TransUNet: Transformer-based U-Net for medical image segmentation.
    
    Args:
        img_size: Input image size
        patch_size: Patch size for ViT
        in_channels: Number of input channels
        out_channels: Number of output channels
        embed_dim: Transformer embedding dimension
        num_heads: Number of attention heads
        num_layers: Number of transformer layers
        decoder_channels: List of decoder channel dimensions
        use_pretrained_vit: Whether to use pretrained ViT from timm
    """
    
    def __init__(
        self,
        img_size=512,
        patch_size=16,
        in_channels=3,
        out_channels=1,
        embed_dim=768,
        num_heads=12,
        num_layers=12,
        decoder_channels=[512, 256, 128, 64],
        use_pretrained_vit=False
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.n_patches = (img_size // patch_size) ** 2
        
        # Try to use pretrained ViT from timm
        if use_pretrained_vit:
            try:
                # Use a small ViT model from timm
                self.vit = timm.create_model(
                    'vit_base_patch16_224',
                    pretrained=True,
                    num_classes=0,  # Remove classification head
                    global_pool=''
                )
                print("✓ Using pretrained ViT from timm")
                self.use_timm = True
            except Exception as e:
                print(f"⚠ Could not load pretrained ViT: {e}")
                print("  Using custom transformer encoder instead")
                self.use_timm = False
                self._init_custom_transformer(in_channels, embed_dim, num_heads, num_layers)
        else:
            self.use_timm = False
            self._init_custom_transformer(in_channels, embed_dim, num_heads, num_layers)
        
        # Hybrid CNN encoder for skip connections
        self.encoder1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        self.encoder2 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        self.encoder3 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        # Bridge to reshape transformer output
        self.bridge = nn.Conv2d(embed_dim, decoder_channels[0], kernel_size=1)
        
        # Decoder
        self.decoder1 = DecoderBlock(decoder_channels[0], decoder_channels[1], skip_channels=256)
        self.decoder2 = DecoderBlock(decoder_channels[1], decoder_channels[2], skip_channels=128)
        self.decoder3 = DecoderBlock(decoder_channels[2], decoder_channels[3], skip_channels=64)
        self.decoder4 = DecoderBlock(decoder_channels[3], decoder_channels[3], skip_channels=0)
        
        # Final output
        self.final = nn.Conv2d(decoder_channels[3], out_channels, kernel_size=1)
    
    def _init_custom_transformer(self, in_channels, embed_dim, num_heads, num_layers):
        """Initialize custom transformer encoder."""
        self.patch_embed = PatchEmbedding(
            self.img_size,
            self.patch_size,
            in_channels,
            embed_dim
        )
        
        # Position embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, embed_dim))
        
        # Transformer encoder
        self.transformer = nn.Sequential(
            *[TransformerEncoder(embed_dim, num_heads) for _ in range(num_layers)]
        )
        
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x):
        """
        Forward pass through TransUNet.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            Output tensor [B, out_channels, H, W] (logits)
        """
        B = x.shape[0]
        
        # CNN encoder for skip connections
        skip1 = self.encoder1(x)  # [B, 64, H, W]
        skip2 = self.encoder2(skip1)  # [B, 128, H/2, W/2]
        skip3 = self.encoder3(skip2)  # [B, 256, H/4, W/4]
        
        # Transformer encoder
        if self.use_timm:
            # Use timm ViT
            vit_out = self.vit.forward_features(x)  # [B, n_patches+1, embed_dim]
            # Remove class token if present
            if vit_out.shape[1] == self.n_patches + 1:
                vit_out = vit_out[:, 1:, :]
            x_transformer = vit_out
        else:
            # Use custom transformer
            x_patches = self.patch_embed(x)  # [B, n_patches, embed_dim]
            x_patches = x_patches + self.pos_embed
            x_transformer = self.transformer(x_patches)
            x_transformer = self.norm(x_transformer)
        
        # Reshape transformer output to 2D feature map
        grid_size = self.img_size // self.patch_size
        x_2d = x_transformer.transpose(1, 2).reshape(B, self.embed_dim, grid_size, grid_size)
        x_2d = self.bridge(x_2d)  # [B, decoder_channels[0], H/16, W/16]
        
        # Decoder with skip connections
        x = self.decoder1(x_2d, skip3)  # [B, 256, H/8, W/8]
        x = self.decoder2(x, skip2)  # [B, 128, H/4, W/4]
        x = self.decoder3(x, skip1)  # [B, 64, H/2, W/2]
        x = self.decoder4(x)  # [B, 64, H, W]
        
        # Final output
        logits = self.final(x)  # [B, out_channels, H, W]
        
        # Ensure output matches input size
        if logits.shape[2:] != (self.img_size, self.img_size):
            logits = F.interpolate(logits, size=(self.img_size, self.img_size), 
                                  mode='bilinear', align_corners=False)
        
        return logits
    
    def predict(self, x):
        """
        Predict with sigmoid activation.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            Probability map [B, out_channels, H, W]
        """
        logits = self.forward(x)
        return torch.sigmoid(logits)


def get_transunet(
    img_size=512,
    in_channels=3,
    out_channels=1,
    use_pretrained=False,
    **kwargs
):
    """
    Factory function to create TransUNet model.
    
    Args:
        img_size: Input image size
        in_channels: Number of input channels
        out_channels: Number of output channels
        use_pretrained: Whether to use pretrained ViT
        
    Returns:
        TransUNet model instance
    """
    model = TransUNet(
        img_size=img_size,
        patch_size=16,
        in_channels=in_channels,
        out_channels=out_channels,
        embed_dim=768,
        num_heads=12,
        num_layers=6,  # Reduced for efficiency
        decoder_channels=[512, 256, 128, 64],
        use_pretrained_vit=use_pretrained
    )
    
    return model


def test_transunet():
    """Test TransUNet model with random input."""
    model = TransUNet(
        img_size=512,
        in_channels=3,
        out_channels=1,
        num_layers=4  # Smaller for testing
    )
    
    # Test with random input
    x = torch.randn(2, 3, 512, 512)
    
    print("Testing TransUNet...")
    print(f"Input shape: {x.shape}")
    
    # Forward pass
    with torch.no_grad():
        output = model(x)
        probs = model.predict(x)
    
    print(f"Output shape (logits): {output.shape}")
    print(f"Output shape (probs): {probs.shape}")
    print(f"Probability range: [{probs.min():.3f}, {probs.max():.3f}]")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n📊 Model Statistics:")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    return model


if __name__ == "__main__":
    test_transunet()
