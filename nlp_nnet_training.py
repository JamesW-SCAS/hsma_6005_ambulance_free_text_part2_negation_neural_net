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
    , nrows=10)
target_column = 'negated'

# Prepare features and target
X = df.drop(target_column, axis=1)
y = df[target_column]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,\
    random_state=seed, stratify=df[target_column])

# Set up TF TextVectorization layer for use in building Neural Net.
max_features = 1000
sequence_length = 50

vectorize_layer = TextVectorization(
    standardize='lower_and_strip_punctuation',
    max_tokens=max_features,
    output_mode='int',
    output_sequence_length=sequence_length)