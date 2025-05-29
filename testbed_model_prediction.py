import tensorflow as tf
from tensorflow import keras
import numpy as np

filename = 'trained_neg_model_v1.keras'
trained_neg_model = keras.models.load_model(filename)

threshold = 0.2
test_sent = ["Gave Oxygen for 20min", "o2 not given"]

# Convert to tensor
tensor = tf.convert_to_tensor(test_sent)

# Predict probabilities
predicted_confidence = trained_neg_model.predict(tensor).flatten()

# Convert probabilities to binary labels
predicted_labels = (predicted_confidence >= threshold).astype(int)

# Display results
for sent, prob, label in zip(test_sent, predicted_confidence, predicted_labels):
    print(f"Sentence: '{sent}' | Probability: {prob:.2f} | Predicted label: {label}")
