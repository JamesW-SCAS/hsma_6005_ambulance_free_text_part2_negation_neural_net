import tensorflow as tf

from tensorflow import keras

filename = 'trained_neg_model.keras'

# Load the model
trained_neg_model = keras.models.load_model(filename)

# Threshold for classifying as positive or negative
threshold = 0.5

# Test sentence
test_sent = ["I did go to school", "oh no you didn't"]

tensor = tf.convert_to_tensor(test_sent)

# Call predict method of model on the test sentence
for x in test_sent:
    predicted_confidence = trained_neg_model.predict(tensor)
    print(f'{x}: {predicted_confidence}')