import tensorflow as tf
from tensorflow import keras
import numpy as np
import pandas as pd

# Load the pre-trained model
filename = 'trained_neg_model_v1.keras'
trained_neg_model = keras.models.load_model(filename)

# Set the threshold for the boolean labels (higher is more likely to be negated)
threshold = 0.2

# Load in the test dataframe
df = pd.read_csv(
    "test_ner_data_feb_2025.csv",
    # 'training_data.csv',
    nrows=20
)

# loop through columns (add more columns to test as required)
# make list of columns
cols = [
    '12_lead_label_sentence',
    'oxygen_label_sentence'
    ]

# loop through columns, testing each
for x in cols:
    # Fill blanks in the sentences and add sentences to a series
    sentences = df[x].fillna('').astype(str)

    # Make predictions on batch of sentences (more efficient)
    tensor = tf.convert_to_tensor(sentences.tolist())
    # Flatten the Numpy arrays so that results can be compared to threshold
    predicted_confidences = trained_neg_model.predict(tensor, verbose=0).flatten()
    # Compare prediction to threshold and store as boolean flag
    predicted_labels = (predicted_confidences >= threshold).astype(int)

    # Store results in new columns
    df[f'neg_conf_{x}'] = predicted_confidences
    df[f'neg_label_{x}'] = predicted_labels