A Python-based image compression tool that utilizes Singular Value Decomposition (SVD) for grayscale images and Higher-Order Singular Value Decomposition (HOSVD)—also known as Tucker Decomposition—for RGB color tensors.

**Overview**:
This project demonstrates how dimensionality reduction in linear algebra can be applied to digital image processing.

Grayscale: Uses standard 2D SVD to truncate the rank of the image matrix.

RGB Color: Uses 3D HOSVD to compress spatial dimensions while maintaining color channel correlations. This is a more mathematically advanced approach than simply compressing R, G, and B channels separately.


**Features**:
Tucker Decomposition: Implements the HOSVD algorithm (unfolding, mode-i products, and core tensor calculation).

Color Space Management: Handles the conversion between OpenCV's BGR format and the RGB format required for mathematical consistency.

Truncated Approximation: Allows for custom rank selection (k) to balance compression ratio vs. image quality.