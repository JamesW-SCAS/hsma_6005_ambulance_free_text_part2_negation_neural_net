import tensorflow as tf
from tensorflow import keras
import numpy as np
import pandas as pd

# Load the pre-trained model
filename = 'trained_neg_model_v1.keras'
trained_neg_model = keras.models.load_model(filename)

# Set the threshold for the boolean labels (higher is more likely to be negated)
threshold = 0.2

'''
Need to:
0. Check with Phil how good he thinks the NER is
1. loop through the fields that have sentences - 12L and O2
2. Create output fields for both 12L and O2, but in a way where more 
fields can be added later - loop?
'''

# Load in the test dataframe
df = pd.read_csv(
    'training_data.csv',
    nrows=20
)

# Fill blanks in the sentences and add sentences to a series
sentences = df['12_lead_label_sentence'].fillna('').astype(str)

# Make predictions on batch of sentences (more efficient)
tensor = tf.convert_to_tensor(sentences.tolist())
# Flatten the Numpy arrays so that results can be compared to threshold
predicted_confidences = trained_neg_model.predict(tensor, verbose=0).flatten()
# Compare prediction to threshold and store as boolean flag
predicted_labels = (predicted_confidences >= threshold).astype(int)

# Store results in new columns
df['predicted_confidence'] = predicted_confidences
df['predicted_label'] = predicted_labels