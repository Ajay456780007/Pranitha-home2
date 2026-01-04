import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, Dropout, Bidirectional, LSTM, Dense
from tensorflow.keras.optimizers import Adam
from Sub_Functions.Evaluate import main_est_parameters


def CNN_BiLSTM_LSTM_1(x_train, x_test, y_train, y_test, epochs):
    # Reshape for Conv1D/LSTM inputs
    x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))
    x_test  = x_test.reshape((x_test.shape[0], x_test.shape[1], 1))

    # Auto-detect number of classes
    num_classes = len(np.unique(y_train))

    # Input layer
    inputs = Input(shape=(x_train.shape[1], 1))

    # --------------------
    # CNN Block
    # --------------------
    x = Conv1D(64, kernel_size=3, activation='relu')(inputs)
    x = Dropout(0.25)(x)

    x = Conv1D(32, kernel_size=3, activation='relu')(x)
    x = Dropout(0.25)(x)

    # --------------------
    # BiLSTM Block
    # --------------------
    x = Bidirectional(LSTM(64, return_sequences=True))(x)
    x = Dropout(0.3)(x)

    # --------------------
    # LSTM Block
    # --------------------
    x = LSTM(32, return_sequences=False)(x)
    x = Dropout(0.3)(x)

    # --------------------
    # Dense Block
    # --------------------
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.25)(x)

    # Output (classification)
    outputs = Dense(num_classes, activation='softmax')(x)

    # Build model
    model = Model(inputs, outputs)

    # Compile
    model.compile(
        optimizer=Adam(learning_rate=0.01),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Train
    model.fit(x_train, y_train, epochs=epochs, batch_size=32, validation_split=0.1)

    # Predict probabilities
    y_pred_prob = model.predict(x_test)

    # Convert to class predictions
    y_pred = np.argmax(y_pred_prob, axis=1)

    # Evaluate using your function
    metrics = main_est_parameters(y_test, y_pred)

    return metrics
