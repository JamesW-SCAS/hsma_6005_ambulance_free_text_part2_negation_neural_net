import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, losses
from tensorflow.keras.layers import TextVectorization
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split

# Set parameters
batch_size = 32
seed = 42
max_features = 1000
sequence_length = 50
embedding_dim = 16
epochs = 20

# Load dataset
df = pd.read_csv('training_data_1.csv'
# , nrows=100
)
target_column = 'negated'
text_column = 'sentence'  

# Extract text and labels as numpy arrays
X = df[text_column].values
y = df[target_column].values

# Split data
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=seed, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.2, random_state=seed, stratify=y_temp
)

# Create and adapt the TextVectorization layer
vectorize_layer = TextVectorization(
    standardize='lower_and_strip_punctuation',
    max_tokens=max_features,
    output_mode='int',
    output_sequence_length=sequence_length
)
vectorize_layer.adapt(X_train)

# Function to vectorize text and return (vectorized_text, label)
def vectorize_text(text, label):
    text = tf.expand_dims(text, -1)
    return vectorize_layer(text), label

# Create tf.data.Dataset objects
train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val))
test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test))

# Shuffle, batch, and map (vectorize) datasets
AUTOTUNE = tf.data.AUTOTUNE

train_ds = (
    train_ds
    .shuffle(buffer_size=len(X_train), seed=seed)
    .batch(batch_size)
    .map(vectorize_text, num_parallel_calls=AUTOTUNE)
    .prefetch(AUTOTUNE)
)
val_ds = (
    val_ds
    .batch(batch_size)
    .map(vectorize_text, num_parallel_calls=AUTOTUNE)
    .prefetch(AUTOTUNE)
)
test_ds = (
    test_ds
    .batch(batch_size)
    .map(vectorize_text, num_parallel_calls=AUTOTUNE)
    .prefetch(AUTOTUNE)
)

# Build model
model = tf.keras.Sequential([
    layers.Embedding(max_features + 1, embedding_dim),
    layers.Dropout(0.2),
    layers.GlobalAveragePooling1D(),
    layers.Dropout(0.2),
    layers.Dense(1)
])

# Compile model
model.compile(
    optimizer='adam',
    loss=losses.BinaryCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# Early stopping
earlystop_callback = EarlyStopping(
    monitor='val_accuracy',
    min_delta=0.001,
    patience=1,
    restore_best_weights=True
)

# Train model
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs,
    # callbacks=[earlystop_callback],
    verbose=1
)

# Evaluate
test_loss, test_acc = model.evaluate(test_ds)
print(f"\nTest accuracy: {test_acc:.3f}")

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
# export_model.save('trained_neg_model_v1.keras')