from utils.imports import logger, tf, np, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from utils.data import Data

class Model:
    def __init__(self, learning_rate=0.01):
        """
        Initializes the Model, prepares data, and builds the TensorFlow model.
        """
        self.data = Data()
        self._check_gpu()
        self.model = self._build_model(learning_rate)

    def _check_gpu(self):
        """Checks for available GPUs and configures them."""
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                logger.info(f"GPU(s) available: {len(gpus)}. Using GPU for training.")
            except RuntimeError as e:
                logger.error(f"Error setting up GPU: {e}")
        else:
            logger.warning("No GPU found. Training will run on CPU.")

    def _build_model(self, learning_rate):
        """Builds a simple logistic regression model using TensorFlow/Keras."""
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(self.data.X_train.shape[1],)),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        logger.info("TensorFlow model built successfully.")
        return model

    def train(self, epochs=100, batch_size=32):
        """Trains the TensorFlow model."""
        self.model.fit(
            self.data.X_train,
            self.data.y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(self.data.X_test, self.data.y_test),
            verbose=1
        )
        logger.info("Model trained successfully.")
        self._evaluate()

    def _evaluate(self):
        """Evaluates the model on the test set."""
        y_prob = self.model.predict(self.data.X_test)
        self.y_pred = (y_prob > 0.5).astype(int)

        self.accuracy = accuracy_score(self.data.y_test, self.y_pred)
        self.precision = precision_score(self.data.y_test, self.y_pred)
        self.recall = recall_score(self.data.y_test, self.y_pred)
        self.f1 = f1_score(self.data.y_test, self.y_pred)
        self.confusion_matrix = confusion_matrix(self.data.y_test, self.y_pred)
        logger.info(f"Accuracy: {self.accuracy:.4f}")
        logger.info(f"Precision: {self.precision:.4f}")
        logger.info(f"Recall: {self.recall:.4f}")
        logger.info(f"F1 Score: {self.f1:.4f}")
        logger.info(f"Confusion Matrix:\n{self.confusion_matrix}")

if __name__ == "__main__":
    model = Model()
    model.train()