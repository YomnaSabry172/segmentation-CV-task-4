# Test images

| File name contains | Image | Used for |
|---|---|---|
| `mri` | brain MRI (grayscale) | thresholding, segmentation |
| `ct` | CT slice (grayscale) | thresholding, segmentation |
| `face` | face photo (color) | segmentation |
| `sphinx` | Sphinx photo (color) | segmentation |

Supported formats: PNG, JPG, BMP, TIFF.

The self-tests (`python -m ...`) pick the first file whose name contains the keyword:
thresholding self-tests use `mri`, segmentation self-tests use `face`.
Names like `mri.png`, `ct_scan.jpg`, `face.jpg` and `sphinx.png` work.
