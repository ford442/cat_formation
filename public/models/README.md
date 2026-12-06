# Cat face models

`cat_box_uint8/` and `cat_landmarks_uint8/` are the TF.js graph models from
[DanielRapp/cat-filter](https://github.com/DanielRapp/cat-filter), copied
unmodified. (`LICENSE-cat-filter.txt` is that repo's MIT licence for its code.)

Per the cat-filter README, the models were trained on data derived from the
NVIDIA cat StyleGAN, which is CC-BY-NC — **non-commercial use only, possibly**.

The larger `uint16` / `f32` variants are not bundled; the app can load them
from jsDelivr with `?precision=uint16` or `?precision=f32`.
