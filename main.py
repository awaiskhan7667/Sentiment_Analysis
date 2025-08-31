from transformers import pipeline
sentiment_pipeline = pipeline("sentiment-analysis",model="distilbert-base-uncased-finetuned-sst-2-english")
data = ["I love you", "I hate you"]
sentiment_pipeline(data)
