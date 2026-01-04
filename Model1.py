import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Dense, Flatten, Dropout
from tensorflow.keras.optimizers import Adam

from Sub_Functions.Evaluate import main_est_parameters


def CNN_1(x_train, x_test, y_train, y_test, epochs):
    # Reshape input → (samples, timesteps, channels)
    x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))
    x_test = x_test.reshape((x_test.shape[0], x_test.shape[1], 1))

    # Number of classes
    num_classes = len(np.unique(y_train))

    # Build CNN model
    model = Sequential()
    model.add(Conv1D(filters=64, kernel_size=3, activation='relu',
                     input_shape=(x_train.shape[1], 1)))
    model.add(Conv1D(filters=32, kernel_size=3, activation='relu'))
    model.add(Flatten())
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.25))

    # Output layer for classification
    model.add(Dense(num_classes, activation='softmax'))

    # Compile
    model.compile(
        optimizer=Adam(learning_rate=0.01),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Train
    model.fit(x_train, y_train, epochs=epochs, batch_size=32)

    # Predict class probabilities
    y_pred_prob = model.predict(x_test)

    # Convert probabilities → class labels
    y_pred = np.argmax(y_pred_prob, axis=1)

    # Evaluation
    metrics = main_est_parameters(y_test, y_pred)

    return metrics
