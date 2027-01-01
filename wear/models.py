"""Keras model builders from notebook 06. Importing does not start a fit."""

import tensorflow as tf
from tensorflow.keras import Model, layers

N_CLASSES = 19
LEARNING_RATE = 1e-3

# 1-D RESIDUAL BLOCK


def residual_block_1d(x, filters, kernel_size=3):
    shortcut = x

    x = layers.Conv1D(filters, kernel_size=kernel_size, padding="same", activation="relu")(x)

    x = layers.BatchNormalization()(x)

    x = layers.Conv1D(filters, kernel_size=kernel_size, padding="same")(x)

    x = layers.BatchNormalization()(x)

    # Match channel count for residual addition.
    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv1D(filters, kernel_size=1, padding="same")(shortcut)

    x = layers.Add()(
        [x, shortcut]
    )

    x = layers.Activation("relu")(x)

    return x

# E5 / E6 MULTI-SCALE RESIDUAL MODEL


def build_e5_multiscale_model(num_classes=N_CLASSES):

    # IMU branch

    imu_input = layers.Input(
        shape=(50, 3),
        name="imu_input",
    )

    branch_3 = layers.Conv1D(32, kernel_size=3, padding="same", activation="relu")(imu_input)

    branch_5 = layers.Conv1D(32, kernel_size=5, padding="same", activation="relu")(imu_input)

    branch_9 = layers.Conv1D(32, kernel_size=9, padding="same", activation="relu")(imu_input)

    imu = layers.Concatenate()(
        [branch_3, branch_5, branch_9]
    )

    imu = layers.BatchNormalization()(imu)

    imu = residual_block_1d(imu, filters=96)

    imu = layers.MaxPooling1D(pool_size=2)(imu)

    imu = residual_block_1d(imu, filters=128)

    imu = layers.GlobalAveragePooling1D()(imu)

    imu = layers.Dense(64, activation="relu", name="imu_embedding")(imu)

    # VideoMAE branch

    video_input = layers.Input(
        shape=(768,),
        name="video_input",
    )

    video = layers.Dense(128, activation="relu")(video_input)

    video = layers.Dropout(0.2)(video)

    video = layers.Dense(64, activation="relu", name="video_embedding")(video)

    # Sensor-location branch

    sensor_input = layers.Input(
        shape=(1,),
        dtype="int32",
        name="sensor_input",
    )

    sensor = layers.Embedding(input_dim=4, output_dim=4)(sensor_input)

    sensor = layers.Flatten()(sensor)

    # Multimodal fusion

    fusion = layers.Concatenate()(
        [imu, video, sensor]
    )

    fusion = layers.Dense(128, activation="relu")(fusion)

    fusion = layers.Dropout(0.3)(fusion)

    output = layers.Dense(num_classes, activation="softmax", name="output")(fusion)

    model = Model(
        inputs=[imu_input, video_input, sensor_input],
        outputs=output,
        name="E5_multiscale_residual",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model

# E10 / E15 ENGINEERED-IMU MODEL


def build_e10_engineered_model(num_classes=N_CLASSES):

    # RAW IMU BRANCH — identical to E5

    imu_input = layers.Input(
        shape=(50, 3),
        name="imu_input",
    )

    branch_3 = layers.Conv1D(32, kernel_size=3, padding="same", activation="relu")(imu_input)

    branch_5 = layers.Conv1D(32, kernel_size=5, padding="same", activation="relu")(imu_input)

    branch_9 = layers.Conv1D(32, kernel_size=9, padding="same", activation="relu")(imu_input)

    imu = layers.Concatenate()(
        [branch_3, branch_5, branch_9]
    )

    imu = layers.BatchNormalization()(imu)

    imu = residual_block_1d(imu, filters=96)

    imu = layers.MaxPooling1D(pool_size=2)(imu)

    imu = residual_block_1d(imu, filters=128)

    imu = layers.GlobalAveragePooling1D()(imu)

    imu = layers.Dense(64, activation="relu", name="imu_embedding")(imu)

    # ENGINEERED IMU BRANCH

    engineered_input = layers.Input(
        shape=(47,),
        name="engineered_input",
    )

    engineered = layers.Dense(64, activation="relu")(engineered_input)

    engineered = layers.BatchNormalization()(engineered)

    engineered = layers.Dropout(0.2)(engineered)

    engineered = layers.Dense(32, activation="relu", name="engineered_embedding")(engineered)

    # VIDEOMAE BRANCH — identical to E5

    video_input = layers.Input(
        shape=(768,),
        name="video_input",
    )

    video = layers.Dense(128, activation="relu")(video_input)

    video = layers.Dropout(0.2)(video)

    video = layers.Dense(64, activation="relu", name="video_embedding")(video)

    # SENSOR BRANCH

    sensor_input = layers.Input(
        shape=(1,),
        dtype="int32",
        name="sensor_input",
    )

    sensor = layers.Embedding(input_dim=4, output_dim=4)(sensor_input)

    sensor = layers.Flatten()(sensor)

    # FUSION

    fusion = layers.Concatenate()(
        [imu, engineered, video, sensor]
    )

    fusion = layers.Dense(128, activation="relu")(fusion)

    fusion = layers.Dropout(0.3)(fusion)

    output = layers.Dense(num_classes, activation="softmax", name="output")(fusion)

    model = Model(
        inputs=[imu_input, video_input, sensor_input, engineered_input],
        outputs=output,
        name="E10_engineered_IMU",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model
