from transformers import pipeline
import gradio as gr

# Load the sentiment analysis pipeline (CPU by default)
sentiment_pipeline = pipeline("sentiment-analysis", device=-1)

# Define the function Gradio will use
def analyze_sentiment(text):
    result = sentiment_pipeline(text)
    return {res['label']: float(res['score']) for res in result}

# Create the Gradio interface
iface = gr.Interface(
    fn=analyze_sentiment,
    inputs=gr.Textbox(lines=2, placeholder="Enter a sentence..."),
    outputs=gr.Label(num_top_classes=2),
    title="Sentiment Analysis",
    description="Enter text to analyze sentiment (positive/negative) using a Hugging Face model on CPU.",
    theme="default"
)

# Launch the app
iface.launch(ssr_mode=True)
