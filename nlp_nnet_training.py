# TO DO LIST
# 1. Change spaCy output to extact the sentence where the Named Entity was found - DONE
# 2. Make the sentence containing the NE the feature for the neural net model - DONE
# 2a. Add synthetic "negations" to the training dataset? - HOLD
# 2b. **Change the spaCy code to only run negation on the NE containing sentence
# 3. Build a binary classifier to test negation on the sentence
# 4. Build a pipeline to run the spaCy model & the neural-net on the raw data
# 5. Custominse a custom spaCy pipeline to do NER?

# Import tensorflow and elements of keras (the API to access tensorflow) that
# we need
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras import losses
from tensorflow.keras import preprocessing
from tensorflow.keras.layers import TextVectorization

from tensorflow.keras.callbacks import EarlyStopping

from sklearn.model_selection import train_test_split

# set batch size
batch_size = 32
# set seed to ensure repeatable test/train/validate splits
seed = 42

# Load dataset
df = pd.read_csv('training_data_1.csv'\
    , nrows=100)
target_column = 'negated'

# Prepare features and target
X = df.drop(target_column, axis=1)
y = df[target_column]

# Split out test and train data
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2,\
    random_state=seed, stratify = y)

# Further split out validation data
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp,\
     test_size=0.2,\
    random_state=seed, stratify = y_temp)

# Print shapes of train/test/val dataframes
print(f'X_train shape: {X_train.shape}, X_test shape: {X_test.shape}, \
X_val shape: {X_val.shape}, y_train shape: {y_train.shape}, \
y_test shape: {y_test.shape}, y_val shape: {y_val.shape}')

# Set up TF TextVectorization layer for use in building Neural Net.
max_features = 1000
sequence_length = 50

vectorize_layer = TextVectorization(
    standardize='lower_and_strip_punctuation',
    max_tokens=max_features,
    output_mode='int',
    output_sequence_length=sequence_length)

# Call adapt on the training text (no labels)
vectorize_layer.adapt(X_train)

# create a function that applies the vectorize_layer.
def vectorize_text(text):
    text = tf.expand_dims(text, -1)
    return vectorize_layer(text)

# Now we've adapted the preprocessing layer (vectorize_layer) to deal with
# integer representations of our text strings, we'll now apply the layer
# to the training, validation and test data sets we created earlier, and
# store them in new variables (so we can still access the raw unprocessed data
# if needed).  This makes sure that all the datasets are prepared in the 
# format needed to be used in the neural network.  We'll use the 
# vectorize_text function we defined above to do this for us.

train_ds = X_train.map(vectorize_text)
val_ds = X_val.map(vectorize_text)
test_ds = X_test.map(vectorize_text)

# Now build the Neural Network
# **CONSIDER - using transfer learning from a pre-trained embedding layer such
# as "https://tfhub.dev/google/nnlm-en-dim50/2" which has been trained on 
# common words.
embedding_dim = 16

model = tf.keras.Sequential([
    layers.Embedding(max_features+1, embedding_dim), # Embedding layer
    layers.Dropout(0.2), # Dropout layer #1, 20% dropout
    layers.GlobalAveragePooling1D(), # GlobalAveragePooling1D layer
    layers.Dropout(0.2), # Dropout layer #2, 20% dropout
    layers.Dense(1)]) # Densely connected layer (output layer)

# Compile model, inc optimizer (Adam), loss function (Binary Crossentropy),
# and perf metrics
model.compile(optimizer='adam',
              loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
              metrics=['accuracy'])

# Set EarlyStopping callback
earlystop_callback = EarlyStopping(
    monitor='val_accuracy',
    min_delta=0.001, # minimum amount accuracy must improve
    patience=1) # No. epochs to wait until training stops

# Now train the model ("fitting")
epochs = 20 # Specify to train for max 20 epochs

history = model.fit(
    train_ds, y_train,
    validation_data=(val_ds, y_val),
    epochs=epochs,
    #callbacks=earlystop_callback,
    verbose=1)

# Now evaluate model on (unseen) test data
loss, accuracy = model.evaluate(test_ds)
print ("EVALUATION ON TEST DATASET")
print (f"Loss : {loss:.2f}")
print (f"Accuracy : {accuracy:.2f}")

# Export the model complete with  vectorization layer, 
# all the layers and trained weights, and a sigmoid output layer
export_model = tf.keras.Sequential([
    vectorize_layer, # The custom function created earlier
    model, # The model, inc its layers and weights
    layers.Activation('sigmoid')]) # Sigmoid activation layer

# Compile the new export model. We use from_logits=False here because
# the sigmoid activation function will normalise the outputs to between 0 and
# 1 anyway
export_model.compile(
    optimizer='adam',
    loss=losses.BinaryCrossentropy(from_logits=False),
    metrics=['accuracy'])

# Save the model so it can be re-used elsewhere without retraining
export_model.save('trained_neg_model.keras')