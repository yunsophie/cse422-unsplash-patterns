# CSE 422 Final Project: Patterns in Photo Collections
We apply SVD and spectral clustering to the Unsplash Lite dataset to find patterns in which photos people save to the same collections, and then test which of those patterns can be seen in the images themselves.

## Inspiration

Sites like Pinterest and Unsplash let people save images into collections they name themselves: "Ocean", "Kitchen ideas", "Phone wallpapers". Each collection is a small decision by a person about which images belong together. Across millions of users, these decisions carry a lot of information about how people think about images.

The project was inspired by a recent Pinterest paper, PinCLIP: Large-scale Foundational Multimodal Representation at Pinterest (Beal et al., 2026). PinCLIP trains Pinterest's image and text embedding with two objectives:

* Image-text alignment: a pin's image should match its own text. 
* Neighbor alignment: pins that are saved to the same boards should have similar embeddings.

While Pinterest shows that adding neighbor alignment improves the model's recommendation accuracy, we want to investigate the isolated impact of this objective. To do this, we study the board signal it learns from on its own and measure what that signal captures that the image does not.

## Setup

Create the conda environment (once):

```bash
conda env create -f environment.yml
```

Activate it (each time you open a new terminal):

```bash
conda activate cse422
```

## Data

The `data/` and `results/` folders are not tracked in git. Download the Unsplash Lite dataset from https://unsplash.com/data and place it in `data/`.
