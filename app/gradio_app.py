import gradio as gr
from src.predict import EmotionPredictor
import logging

try:
    import spaces
    gpu_decorator = spaces.GPU
except ImportError:
    gpu_decorator = lambda fn: fn

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

_predictor = None


def get_predictor():
    global _predictor
    if _predictor is None:
        _predictor = EmotionPredictor(models_dir="models")
    return _predictor


@gpu_decorator
def classify_image(img):
    if img is None:
        return None
    return get_predictor().predict_image(img)


def launch_app():
    # Preload only when running locally without ZeroGPU worker isolation
    if gpu_decorator is not getattr(__import__('sys').modules.get('spaces', None), 'GPU', None):
        try:
            get_predictor()
        except Exception as e:
            logging.error(f"Failed to load model for Gradio app: {e}")
            print("Please ensure the model is trained before running the app.")
            return

    theme = gr.themes.Glass(
        primary_hue="indigo",
        secondary_hue="blue",
        neutral_hue="slate",
    ).set(
        button_primary_background_fill="*primary_500",
        button_primary_background_fill_hover="*primary_600",
    )

    with gr.Blocks(theme=theme, title="Emotion Recognition AI") as demo:
        gr.Markdown(
            """
            # 🎭 Human Emotion Recognition Engine
            ### Real-time Facial Expression Analysis using Deep Learning
            
            This application uses a custom **Convolutional Neural Network (CNN)** trained on the FER2013 dataset. 
            It leverages **MTCNN** for robust face detection and cropping before passing the face into the CNN for emotion classification.
            
            **Instructions:**
            1. Upload an image of a face or use your webcam.
            2. Click **Predict Emotion** to analyze the expression.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(type="numpy", label="Input Image (Upload or Webcam)")
                submit_btn = gr.Button("🔍 Predict Emotion", variant="primary", size="lg")

            with gr.Column(scale=1):
                output_labels = gr.Label(num_top_classes=7, label="Predicted Emotion Probabilities")

        submit_btn.click(fn=classify_image, inputs=input_image, outputs=output_labels)

        gr.Markdown(
            """
            ---
            *Built with TensorFlow, OpenCV, and Gradio.*
            """
        )

    demo.launch(share=False)


if __name__ == "__main__":
    launch_app()
