import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

from Sub_Functions.Evaluate import main_est_parameters


def BiLSTM_1(x_train, x_test, y_train, y_test, epochs):
    """
    Pure BiLSTM Classification Model
    ----------------------------------
    - Automatically detects number of classes
    - Uses sparse categorical crossentropy
    - Reshapes data for LSTM: (samples, timesteps, features)
    """

    # Reshape input → (samples, timesteps, features)
    x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))
    x_test = x_test.reshape((x_test.shape[0], x_test.shape[1], 1))

    # Detect number of classes
    num_classes = len(np.unique(y_train))

    # Build BiLSTM model
    model = Sequential()
    model.add(Bidirectional(LSTM(64, return_sequences=True), input_shape=(x_train.shape[1], 1)))
    model.add(Dropout(0.3))

    model.add(Bidirectional(LSTM(32, return_sequences=False)))
    model.add(Dropout(0.3))

    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.25))

    # Output layer for classification
    model.add(Dense(num_classes, activation='softmax'))

    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=0.01),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Train model
    model.fit(x_train, y_train, epochs=epochs, batch_size=32, validation_split=0.1)

    # Predict class probabilities
    y_pred_prob = model.predict(x_test)

    # Convert probability → class label
    y_pred = np.argmax(y_pred_prob, axis=1)

    # Evaluate
    metrics = main_est_parameters(y_test, y_pred)

    return metrics
