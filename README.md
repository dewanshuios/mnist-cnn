# MNIST CNN

A convolutional neural network (CNN) project for classifying handwritten digits
(0–9) from MNIST using PyTorch. The task is supervised because each image comes
with a label that gives the correct digit.

## Project structure

| File | Role |
| --- | --- |
| [dataset.py](dataset.py) | Downloads MNIST into `./data`, converts images to tensors, and defines the data loaders. |
| [model.py](model.py) | Defines the CNN in `create_model()` using `nn.Sequential`. |
| [train.py](train.py) | Defines the entry point. Running the file directly calls `main()`, which sets up the data loaders before creating the model. |

## Dataset

Each image is 28 × 28 pixels with one grayscale channel. `ToTensor()` converts
the image to a tensor with shape `(1, 28, 28)` and scales pixel values to the
range `[0, 1]`.

The loader code is set up for 50,000 training images, 10,000 validation images,
and the separate 10,000-image MNIST test set. The intended training and
validation split uses seed 42. The default batch size is 32, and only the
training loader is configured to shuffle.

## CNN architecture

The model applies two blocks of convolution, ReLU, and max pooling, then uses
fully connected layers to produce one score per digit. Shapes below are for
one image and omit the batch dimension.

| Operation | Output shape | What it does |
| --- | --- | --- |
| Input | `1 × 28 × 28` | One grayscale image |
| `Conv2d(1, 8, 3)` → `ReLU()` | `8 × 26 × 26` | Uses eight 3 × 3 filters to learn patterns such as strokes and curves. ReLU sets negative activations to zero. |
| `MaxPool2d(2)` | `8 × 13 × 13` | Keeps the largest activation in each 2 × 2 window. |
| `Conv2d(8, 16, 3)` → `ReLU()` | `16 × 11 × 11` | Combines the earlier feature maps into 16 new ones. |
| `MaxPool2d(2)` | `16 × 5 × 5` | Reduces the spatial dimensions again, rounding down. |
| `Flatten()` | `400` | Turns the 16 feature maps into a vector of 16 × 5 × 5 values. |
| `Linear(400, 64)` → `ReLU()` | `64` | Combines those values into 64 hidden features. |
| `Linear(64, 10)` | `10` | Returns ten raw scores (logits), one per digit. |

## Current status

Data loading and model definition are in place. The dataset split still calls
`datasets.MNIST()` where it needs `torch.utils.data.random_split()`, so
`python train.py` stops during data setup. The training loop and evaluation
are still pending.
