import tensorflow as tf
from tensorflow import keras
import numpy as np
import pandas as pd

# Load the pre-trained model
filename = 'trained_neg_model_v1.keras'
trained_neg_model = keras.models.load_model(filename)

# Set the threshold for the boolean labels (higher is more likely to be negated)
threshold = 0.2
# test_sent = ["Gave Oxygen for 20min", "o2 not given", "full 12 lead ecg refused"]

# Load in the test dataframe
df = pd.read_csv(
    'training_data.csv',
    nrows=2
)

# Apply the predictor to each row in the dataframe
# for index, row in df.iterrows():

sentences = df['12_lead_label_sentence'].fillna('').astype(str)

# Batch prediction
tensor = tf.convert_to_tensor(sentences.tolist())
predicted_confidences = trained_neg_model.predict(tensor, verbose=0).flatten()
predicted_labels = (predicted_confidences >= threshold).astype(int)

# Store results
df['predicted_confidence'] = predicted_confidences
df['predicted_label'] = predicted_labels