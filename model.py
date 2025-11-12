import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

logging.basicConfig()
logger = logging.getLogger('models')
logger.setLevel(logging.DEBUG)


def depthwise_separable_conv(input_channels, output_channels):
    """Depthwise separable convolution: depthwise + pointwise."""
    depthwise = nn.Conv2d(input_channels, input_channels, kernel_size=3,
                         padding=1, groups=input_channels)
    pointwise = nn.Conv2d(input_channels, output_channels, kernel_size=1)
    return nn.Sequential(depthwise, pointwise)


def block_conv_bn_act(input_channels, output_channels, convolution, activation):
    """Basic convolutional block: Conv + (BN) + Activation."""
    if convolution == 'regular':
        layer_conv = nn.Conv2d(input_channels, output_channels, 
                              kernel_size=3, padding=1)
    elif convolution == 'depthwise_separable':
        layer_conv = depthwise_separable_conv(input_channels, output_channels)
    else:
        raise ValueError(f'Invalid convolution type: {convolution}')
    
    if activation == 'relu':
        layer_act = nn.ReLU(inplace=True)
    elif activation == 'selu':
        layer_act = nn.SELU(inplace=True)
    elif activation == 'elu':
        layer_act = nn.ELU(1, inplace=True)
    else:
        raise ValueError(f'Invalid activation: {activation}')
    
    block = [layer_conv]
    if activation == 'relu':
        block.append(nn.BatchNorm2d(output_channels))
    block.append(layer_act)
    
    return nn.Sequential(*block)


class Encoder(nn.Module):
    """Encoder block for U-Net downsampling path."""
    
    def __init__(self, input_channels, output_channels, depth=2,
                 convolution='regular', activation='relu'):
        super().__init__()
        self.layers = nn.Sequential()
        
        for i in range(depth):
            if i == 0:
                block = block_conv_bn_act(input_channels, output_channels,
                                         convolution, activation)
            else:
                block = block_conv_bn_act(output_channels, output_channels,
                                         convolution, activation)
            self.layers.add_module(f'conv_3x3_{i}', block)
    
    def forward(self, x):
        processed = self.layers(x)
        pooled = F.max_pool2d(processed, 2, 2)
        return processed, pooled


class Decoder(nn.Module):
    """Decoder block for U-Net upsampling path."""
    
    def __init__(self, input_channels, output_channels, depth=2, 
                 mode='bilinear', convolution='regular', activation='relu'):
        super().__init__()
        self.layers = nn.Sequential()
        self.ups_mode = mode
        
        for i in range(depth):
            if i == 0:
                block = block_conv_bn_act(input_channels, output_channels,
                                         convolution, activation)
            else:
                block = block_conv_bn_act(output_channels, output_channels,
                                         convolution, activation)
            self.layers.add_module(f'conv_3x3_{i}', block)
    
    def forward(self, x_big, x):
        """
        Args:
            x_big: High-res feature from encoder (skip connection)
            x: Low-res feature to be upsampled
        """
        x_ups = F.interpolate(x, size=x_big.size()[-2:], 
                             mode=self.ups_mode, align_corners=True)
        y_cat = torch.cat([x_ups, x_big], 1)
        y = self.layers(y_cat)
        return y


class UNetLext(nn.Module):
    """
    U-Net architecture with configurable depth and width.
    
    Based on implementation by Aleksei Tiulpin, University of Oulu, 2017.
    """
    
    def __init__(self, basic_width=32, depth=7, center_depth=2,
                 input_channels=3, output_channels=1,
                 convolution='regular', activation='relu',
                 pretrained=False, path_pretrained=None,
                 restore_weights=False, path_weights=None, **kwargs):
        """
        Args:
            basic_width: Base number of channels
            depth: Number of encoder/decoder levels
            center_depth: Number of conv blocks in center
            input_channels: Input image channels
            output_channels: Output mask channels
            convolution: 'regular' or 'depthwise_separable'
            activation: 'relu', 'selu', or 'elu'
        """
        assert depth >= 2
        super().__init__()
        
        if kwargs:
            logger.warning(f'Unused arguments: {kwargs}')
        
        modules = OrderedDict()
        
        # Build encoder path
        modules['down1'] = Encoder(input_channels, basic_width,
                                  activation=activation)
        
        for level in range(2, depth + 1):
            mul_in = 2 ** (level - 2)
            mul_out = 2 ** (level - 1)
            modules[f'down{level}'] = Encoder(
                basic_width * mul_in, basic_width * mul_out,
                convolution=convolution, activation=activation
            )
        
        # Build center block
        modules['center'] = nn.Sequential(
            *[block_conv_bn_act(basic_width * mul_out, basic_width * mul_out,
                               convolution, activation)
              for _ in range(center_depth)]
        )
        
        # Build decoder path
        for level in reversed(range(2, depth + 1)):
            mul_in = 2 ** (level - 1)
            modules[f'up{level}'] = Decoder(
                2 * basic_width * mul_in, basic_width * mul_in // 2,
                convolution=convolution, activation=activation
            )
        
        modules['up1'] = Decoder(basic_width * 2, basic_width * 2,
                                convolution=convolution, activation=activation)
        
        # Final 1x1 conv
        modules['mixer'] = nn.Conv2d(basic_width * 2, output_channels,
                                    kernel_size=1, padding=0, stride=1, bias=True)
        
        self.__dict__['_modules'] = modules
        
        if pretrained:
            self.load_state_dict(torch.load(path_pretrained))
        if restore_weights:
            self.load_state_dict(torch.load(path_weights))
    
    def forward(self, x):
        """Forward pass with skip connections."""
        encoded_results = {}
        out = x.float()
        
        # Encoder path
        for name in self._modules:
            if name.startswith('down'):
                layer = self._modules[name]
                convolved, pooled = layer(out)
                encoded_results[name] = convolved
                out = pooled
        
        # Center
        out = self.center(out)
        
        # Decoder path
        for name in self._modules:
            if name.startswith('up'):
                layer = self._modules[name]
                out = layer(encoded_results[f'down{name[-1]}'], out)
        
        return self.mixer(out)
