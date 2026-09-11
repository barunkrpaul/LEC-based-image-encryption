# Test images

The USC-SIPI standard test images are **not redistributed** in this repository.

Fetch them here before running the experiments:

```bash
BASE=https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images
curl -L -o lena.tif    $BASE/lena_color_512.tif
curl -L -o baboon.tif  $BASE/mandril_color.tif
curl -L -o peppers.tif $BASE/peppers_color.tif
```

Or obtain them from the official database at https://sipi.usc.edu/database/
and rename to `lena.tif`, `baboon.tif`, `peppers.tif` (512x512 colour).

Scripts expect exactly these three filenames in this directory.
