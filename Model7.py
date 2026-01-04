import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Dropout, Flatten, Dense
from tensorflow.keras.optimizers import Adam
from sklearn.neighbors import KNeighborsClassifier
from Sub_Functions.Evaluate import main_est_parameters


def CNN_KNN_1(x_train, x_test, y_train, y_test, epochs, knn_neighbors=5):
    # Reshape input → (samples, timesteps, channels)
    x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))
    x_test  = x_test.reshape((x_test.shape[0], x_test.shape[1], 1))

    # --------------------------
    # Build CNN Feature Extractor
    # --------------------------
    model = Sequential()
    model.add(Conv1D(filters=64, kernel_size=3, activation='relu',
                     input_shape=(x_train.shape[1], 1)))
    model.add(Dropout(0.25))

    model.add(Conv1D(filters=32, kernel_size=3, activation='relu'))
    model.add(Dropout(0.25))

    model.add(Flatten())

    # Feature embedding layer
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.3))

    # Compile model (no classification training)
    model.compile(optimizer=Adam(learning_rate=0.01), loss='mse')

    # Train CNN using dummy labels (self-supervised feature learning)
    model.fit(x_train, np.zeros((x_train.shape[0], 128)),
              epochs=epochs, batch_size=32, validation_split=0.1)

    # --------------------------
    # Extract Features
    # --------------------------
    train_features = model.predict(x_train)
    test_features  = model.predict(x_test)

    # --------------------------
    # Train + Predict using KNN
    # --------------------------
    knn = KNeighborsClassifier(n_neighbors=knn_neighbors)
    knn.fit(train_features, y_train)

    y_pred = knn.predict(test_features)

    # --------------------------
    # Evaluate
    # --------------------------
    metrics = main_est_parameters(y_test, y_pred)

    return metrics
