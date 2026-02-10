"""
Model factory for creating segmentation models.
"""

from .unet import get_unet
from .transunet import get_transunet
from .segformer import get_segformer


def get_model(model_name, **kwargs):
    """
    Factory function to create a segmentation model.
    
    Args:
        model_name: Name of the model ('unet', 'transunet', or 'segformer')
        **kwargs: Additional arguments for the model
        
    Returns:
        Model instance
    """
    model_name = model_name.lower()
    
    if model_name == 'unet':
        return get_unet(**kwargs)
    elif model_name == 'transunet':
        return get_transunet(**kwargs)
    elif model_name == 'segformer':
        return get_segformer(**kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}. Choose 'unet', 'transunet', or 'segformer'")


__all__ = ['get_model', 'get_unet', 'get_transunet', 'get_segformer']
