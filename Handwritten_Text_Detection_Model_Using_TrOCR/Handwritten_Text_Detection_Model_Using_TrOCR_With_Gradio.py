"""
    colab NoteBook link
    https://colab.research.google.com/drive/1QicC9irlxqqD1ZeJ3QdyxW2SE0GC0iDV
"""

!pip install transformers datasets torchvision torchaudio
!pip install accelerate

from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch
import gradio as gr
import cv2
import numpy as np


processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)


def recognize_text(image):

    image = np.array(image)


    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(device)


    generated_ids = model.generate(pixel_values)


    generated_text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0]

    return generated_text



interface = gr.Interface(
    fn=recognize_text,
    inputs=gr.Image(type="pil", label="Upload Handwritten Image"),
    outputs=gr.Textbox(label="Detected Text"),
    title="Handwritten Text Recognition",
    description="Upload a handwritten image and the model will detect the text."
)


interface.launch()

