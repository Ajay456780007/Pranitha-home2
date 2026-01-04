import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from Sub_Functions.Evaluate import main_est_parameters


def ANN_1(x_train, x_test, y_train, y_test, epochs):
    # Number of classes
    num_classes = len(np.unique(y_train))

    # Build ANN model
    model = Sequential()

    # Input + Hidden Layer 1
    model.add(Dense(128, activation='relu', input_shape=(x_train.shape[1],)))
    model.add(Dropout(0.3))

    # Hidden Layer 2
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.3))

    # Hidden Layer 3
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(0.25))

    # Output Layer
    model.add(Dense(num_classes, activation='softmax'))

    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=0.01),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Train the model
    model.fit(x_train, y_train, epochs=epochs, batch_size=32, validation_split=0.1)

    # Predict probabilities
    y_pred_prob = model.predict(x_test)

    # Convert probabilities → class labels
    y_pred = np.argmax(y_pred_prob, axis=1)

    # Evaluate
    metrics = main_est_parameters(y_test, y_pred)

    return metrics
