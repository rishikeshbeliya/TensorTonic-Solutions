import torch
import torch.nn.functional as F 

def alexnet_conv1(image: torch.Tensor, kernel: torch.Tensor, bias: torch.Tensor,
                  stride: int, padding: int) -> torch.Tensor:
    """
    Returns the NHWC convolution output with shape (B, H_out, W_out, C_out) and the dtype of image.
    """
    #image --> BHWC (TensorFlow) ----> NCHW with image dtype
    image_nchw = image.permute(0,3,1,2)

    #kernel ---> HWIO (TensorFlow) -----> OIHW
    kernel_oihw = (kernel.permute(3,2,0,1)).to(dtype = image.dtype)

    out_nhwc = F.conv2d(
                        input = image_nchw,
                        weight = kernel_oihw,
                        bias = bias.to(dtype = image.dtype),
                        padding = padding,
                        stride = stride
                    )
    # Back to NHWC: BCHW (0, 1, 2, 3) -> BHWC (0, 2, 3, 1)
    output = out_nhwc.permute(0, 2, 3, 1)
    return output