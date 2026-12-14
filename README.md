# MNIST CNN

A convolutional neural network (CNN) project for classifying handwritten digits
(0–9) from MNIST using PyTorch. The task is supervised because each image comes
with a label that gives the correct digit.

## Project structure

| File | Role |
| --- | --- |
| [dataset.py](dataset.py) | Downloads MNIST into `./data`, converts images to tensors, and defines the data loaders. |
| [model.py](model.py) | Defines the CNN in `create_model()` using `nn.Sequential`. |
| [train.py](train.py) | Sets up the model and data loaders, runs training, and reports metrics. |
| [evaluate.py](evaluate.py) | Computes validation loss and test accuracy. |
| [checkpoint.py](checkpoint.py) | Saves and loads model weights. |
| [config.py](config.py) | Defines the checkpoint path. |
| [pre_trained.py](pre_trained.py) | Evaluates the saved model on the MNIST test set. |

## Dataset

Each image is 28 × 28 pixels with one grayscale channel. `ToTensor()` converts
the image to a tensor with shape `(1, 28, 28)` and scales pixel values to the
range `[0, 1]`.

The loader code is set up for 50,000 training images, 10,000 validation images,
and the separate 10,000-image MNIST test set. The training and validation split uses seed 42 so the same images are held out
for validation each run. The default batch size is 32, and only the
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

## Training and evaluation

Run `python train.py` from the project directory with PyTorch and torchvision
installed. The script downloads MNIST as needed.

- **Training.** SGD updates the weights using cross-entropy loss. The script
  reports training loss and accuracy after each of five epochs.
- **Validation.** After each epoch, the script reports average cross-entropy
  loss on the held-out validation images.
- **Testing.** After training, the script picks the digit with the highest logit
  for each test image and reports the percentage it classified correctly.

Both evaluation functions call `model.eval()` to switch the model to evaluation
mode and use `@torch.no_grad()` to disable gradient tracking.

## Saved model

`python train.py` saves the final epoch’s model weights to
`checkpoints/mnist_cnn.pth`. Once the checkpoint exists, run
`python pre_trained.py` to load those weights and report MNIST test accuracy
without retraining.
