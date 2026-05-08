# Handwritten Text Recognition (TrOCR)

This project is a simple OCR system for handwritten text using Microsoft TrOCR model with a Gradio interface.

## Overview

The model takes an image containing handwritten text and returns the predicted text using a pretrained Transformer-based OCR model.

## Model

- microsoft/trocr-base-handwritten
- Built using Hugging Face Transformers

## Libraries Used

- transformers
- torch
- gradio
- opencv-python
- numpy
- pillow

## How It Works

1. User uploads an image
2. Image is converted to tensor using TrOCR processor
3. Model generates token predictions
4. Tokens are decoded into text output
