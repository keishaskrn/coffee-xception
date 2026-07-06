import os
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.applications import Xception
from tensorflow.keras.applications.xception import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

# ==========================
# KONFIGURASI
# ==========================

IMG_HEIGHT = 299
IMG_WIDTH = 299

BATCH_SIZE = 32

INITIAL_EPOCHS = 10
FINE_TUNE_EPOCHS = 10

TRAIN_DIR = "dataset_new/train"
VALID_DIR = "dataset_new/val"
TEST_DIR = "dataset_new/test"

MODEL_DIR = "model"
MODEL_NAME = "xception_coffee.keras"

os.makedirs(MODEL_DIR, exist_ok=True)

# ==========================
# DATA AUGMENTATION
# ==========================

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    zoom_range=0.2,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest"
)

valid_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)

valid_generator = valid_datagen.flow_from_directory(
    VALID_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

print("\nClass Index")
print(train_generator.class_indices)

NUM_CLASSES = len(train_generator.class_indices)

# ==========================
# LOAD XCEPTION
# ==========================

base_model = Xception(
    weights="imagenet",
    include_top=False,
    input_shape=(299,299,3)
)

base_model.trainable = False

# ==========================
# BUILD MODEL
# ==========================

x = base_model.output

x = GlobalAveragePooling2D()(x)

x = Dropout(0.5)(x)

x = Dense(
    256,
    activation="relu"
)(x)

x = Dropout(0.3)(x)

predictions = Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = Model(
    inputs=base_model.input,
    outputs=predictions
)

model.compile(

    optimizer=tf.keras.optimizers.Adam(1e-4),

    loss="categorical_crossentropy",

    metrics=["accuracy"]

)

model.summary()

# ==========================
# CALLBACK
# ==========================

checkpoint = ModelCheckpoint(

    os.path.join(MODEL_DIR, MODEL_NAME),

    monitor="val_accuracy",

    save_best_only=True,

    verbose=1

)

earlystop = EarlyStopping(

    monitor="val_loss",

    patience=5,

    restore_best_weights=True

)

reduce = ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.2,

    patience=3,

    verbose=1

)

callbacks = [

    checkpoint,

    earlystop,

    reduce

]

# ==========================
# TRAINING
# ==========================

history = model.fit(

    train_generator,

    validation_data=valid_generator,

    epochs=INITIAL_EPOCHS,

    callbacks=callbacks

)

# ==========================
# FINE TUNING
# ==========================

base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(

    optimizer=tf.keras.optimizers.Adam(1e-5),

    loss="categorical_crossentropy",

    metrics=["accuracy"]

)

history_fine = model.fit(

    train_generator,

    validation_data=valid_generator,

    epochs=FINE_TUNE_EPOCHS,

    callbacks=callbacks

)

# ==========================
# EVALUASI
# ==========================

loss, accuracy = model.evaluate(test_generator)

print("="*40)
print("TEST ACCURACY :", round(accuracy*100,2), "%")
print("TEST LOSS     :", loss)
print("="*40)

# ==========================
# SAVE MODEL
# ==========================

model.save(

    os.path.join(MODEL_DIR, MODEL_NAME)

)

print("\nModel berhasil disimpan.")

# ==========================
# GRAFIK
# ==========================

acc = history.history["accuracy"] + history_fine.history["accuracy"]

val_acc = history.history["val_accuracy"] + history_fine.history["val_accuracy"]

loss = history.history["loss"] + history_fine.history["loss"]

val_loss = history.history["val_loss"] + history_fine.history["val_loss"]

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)

plt.plot(acc,label="Training")

plt.plot(val_acc,label="Validation")

plt.title("Accuracy")

plt.legend()

plt.subplot(1,2,2)

plt.plot(loss,label="Training")

plt.plot(val_loss,label="Validation")

plt.title("Loss")

plt.legend()

plt.tight_layout()

plt.savefig("training_result.png")

plt.show()