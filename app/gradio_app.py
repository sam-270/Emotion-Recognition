import gradio as gr
from src.predict import EmotionPredictor
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def launch_app():
    try:
        predictor = EmotionPredictor(models_dir="models")
    except Exception as e:
        logging.error(f"Failed to load model for Gradio app: {e}")
        print("Please ensure the model is trained before running the app.")
        return

    def classify_image(img):
        if img is None:
            return None
        return predictor.predict_image(img)

    # Use a premium glass theme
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
        
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)

if __name__ == "__main__":
    launch_app()
