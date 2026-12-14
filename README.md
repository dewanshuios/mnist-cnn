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
| [confusion_matrix.py](confusion_matrix.py) | Counts predictions by actual and predicted digit and reports per-digit metrics. |
| [visualize.py](visualize.py) | Plots training accuracy, misclassified images, and the confusion matrix. |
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

From the project directory, create a virtual environment and install the
dependencies. This setup was tested with Python 3.9.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
```

The script downloads MNIST as needed.

- **Training.** SGD updates the weights using cross-entropy loss. The script
  reports training loss and accuracy after each of five epochs.
- **Validation.** After each epoch, the script reports average cross-entropy
  loss on the held-out validation images.
- **Testing.** After training, the script picks the digit with the highest logit
  for each test image and reports the percentage it classified correctly.

Both evaluation functions call `model.eval()` to switch the model to evaluation
mode and use `@torch.no_grad()` to disable gradient tracking.

The training accuracy plot shows progress by epoch. The confusion matrix
heatmap uses rows for actual digits and columns for predicted digits. The
misclassified image grid shows the true digit, predicted digit, and model
confidence for a sample of errors.

With an interactive plotting backend, close each plot window to continue. Test
accuracy prints after the evaluation plots close.

## Tests

Run `python -m unittest discover -s tests -v` from the project directory.
The tests use small synthetic batches and run without downloading MNIST.

## Saved model

`python train.py` saves the final epoch’s model weights to
`checkpoints/mnist_cnn.pth`. Once the checkpoint exists, run
`python pre_trained.py` to load those weights and report MNIST test accuracy
without retraining.

## Baseline results

One five-epoch MNIST run reached **97.36% test accuracy** (9,736 of 10,000
images). Reloading the saved checkpoint with `python pre_trained.py` reproduced
the same accuracy.

| Epoch | Training loss | Training accuracy | Validation loss |
| --- | --- | --- | --- |
| 1 | 1.1386 | 64.03% | 0.3414 |
| 2 | 0.2689 | 91.84% | 0.2168 |
| 3 | 0.1709 | 94.78% | 0.1578 |
| 4 | 0.1281 | 96.11% | 0.1312 |
| 5 | 0.1057 | 96.71% | 0.1056 |

The most frequent test error was predicting **5** for an actual **3** (15
times). Digit **9** had the lowest recall at **0.95**.
