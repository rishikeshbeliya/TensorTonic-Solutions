import torch
import torch.nn.functional as F

def alexnet_conv1(image: torch.Tensor, kernel: torch.Tensor, bias: torch.Tensor,
                  stride: int, padding: int) -> torch.Tensor:
    """
    Returns the NHWC convolution output with shape (B, H_out, W_out, C_out) and the dtype of image.
    """
    #1. image shape: (BHWC) ----> BCHW because we ar using PyTorch
    image_bchw = (image.permute(0,3,1,2)).to(dtype=image.dtype)

    #2. Kernel i.e. weight shape: HWCinCout ----> C-out, Cin, H, W
    kernel_iohw = (kernel.permute(3,2,0,1)).to(dtype=image.dtype)

    #n. conv2d
    img_conv = F.conv2d(
                       input = image_bchw,
                       weight= kernel_iohw,
                       bias = bias.to(dtype=image.dtype),
                       padding = padding,
                       stride = stride,
                       )

    return img_conv.permute(0,2,3,1) #back to the desire output