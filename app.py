import gradio as gr
import numpy as np
from PIL import Image
import tensorflow as tf

MODEL_PATH = "pneumonia_cnn_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)

def predict_xray(image):
    if image is None:
        return "No image provided", {}
    gray = image.convert("L").resize((128, 128))
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=(0, -1))

    pneumonia_prob = float(model.predict(arr, verbose=0)[0][0])
    normal_prob = 1.0 - pneumonia_prob
    label = "PNEUMONIA" if pneumonia_prob >= 0.5 else "NORMAL"

    probs = {
        "NORMAL": round(normal_prob, 4),
        "PNEUMONIA": round(pneumonia_prob, 4),
    }
    return label, probs

with gr.Blocks(title="Chest X-Ray Pneumonia Classification (Custom CNN)") as demo:
    gr.Markdown("# Human Disease Classification: Chest X-Ray Pneumonia (Custom CNN)")
    gr.Markdown("Upload a chest X-ray image (JPG, JPEG, or PNG) to classify as **NORMAL** or **PNEUMONIA**.")
    gr.Markdown(
        "**Disclaimer:** This application is for academic and research use only and is **not** a medical diagnostic tool. "
        "Please upload only non-identifiable images without private patient information."
    )

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Upload Chest X-Ray (JPG/JPEG/PNG)")
            with gr.Row():
                classify_btn = gr.Button("Classify Image", variant="primary")
                clear_btn = gr.ClearButton(components=[image_input], value="Reset / Clear")
        with gr.Column():
            pred_label = gr.Textbox(label="Predicted Category", interactive=False)
            pred_probs = gr.Label(label="Class-wise Probability Scores", num_top_classes=2)

    classify_btn.click(fn=predict_xray, inputs=image_input, outputs=[pred_label, pred_probs])
    clear_btn.add([pred_label, pred_probs])

if __name__ == "__main__":
    demo.launch()
