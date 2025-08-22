
from utils.imports import logger, load_breast_cancer, train_test_split, StandardScaler

class Data:
    def __init__(self, test_size=0.2, random_state=42):
        """
        Initializes the Data object by loading, splitting, and scaling the dataset.
        """
        self.scaler = StandardScaler()
        self.test_size = test_size
        self.random_state = random_state
        self._prepare_data()

    def _load_dataset(self) -> tuple:
        logger.info("Loading breast cancer dataset.")
        return load_breast_cancer(return_X_y=True)

    def _prepare_data(self) -> None:
        """Orchestrates the data loading, splitting, and normalization process."""
        X, y = self._load_dataset()
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        logger.info(f"Data split into training and testing sets. Test size: {self.X_test.shape[0]} samples.")
        self._normalize_data()

    def _normalize_data(self) -> None:
        logger.info("Normalizing data with StandardScaler.")
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
