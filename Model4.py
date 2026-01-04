import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from Sub_Functions.Evaluate import main_est_parameters


def CNN_BiLSTM_1(x_train, x_test, y_train, y_test, epochs):

    # Reshape input → (samples, timesteps, channels)
    x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))
    x_test = x_test.reshape((x_test.shape[0], x_test.shape[1], 1))

    # Number of classes
    num_classes = len(np.unique(y_train))

    # Build model
    model = Sequential()

    # CNN Feature Extraction
    model.add(Conv1D(filters=64, kernel_size=3, activation='relu',
                     input_shape=(x_train.shape[1], 1)))
    model.add(Conv1D(filters=32, kernel_size=3, activation='relu'))
    model.add(Dropout(0.25))

    # BiLSTM for sequential learning
    model.add(Bidirectional(LSTM(64, return_sequences=False)))
    model.add(Dropout(0.3))

    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.25))

    # Output Layer
    model.add(Dense(num_classes, activation='softmax'))

    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=0.01),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Train
    model.fit(x_train, y_train, epochs=epochs, batch_size=32, validation_split=0.1)

    # Predict probabilities
    y_pred_prob = model.predict(x_test)

    # Convert to class labels
    y_pred = np.argmax(y_pred_prob, axis=1)

    # Evaluate
    metrics = main_est_parameters(y_test, y_pred)

    return metrics
