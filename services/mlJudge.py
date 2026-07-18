import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


class DebateRegressionJudge:

    def __init__(self):
        self.model = None

    def extract_NLP_features(self, text):
        words = text.split()

        word_count = len(words)

        unique_words = len(set(words))

        if word_count == 0:
            complexity = 0
        else:
            complexity = unique_words / word_count

        positive_words = [
            "good", "better", "best", "benefit",
            "improve", "effective", "strong",
            "successful", "important", "positive",
            "efficient", "safe"
        ]

        negative_words = [
            "bad", "worse", "risk", "problem",
            "harm", "danger", "weak",
            "negative", "expensive", "pollution",
            "failure"
        ]

        sentiment = 0

        for word in words:
            w = word.lower().strip(".,!?")

            if w in positive_words:
                sentiment += 1

            if w in negative_words:
                sentiment -= 1

        return {
            "word_count": word_count,
            "complexity_score": complexity,
            "sentiment": sentiment
        }

    def train_model(self, dataset_path):

        print("Loading dataset...")

        data = pd.read_csv(dataset_path)

        features = []

        for text in data["debate_text"]:
            values = self.extract_NLP_features(text)

            features.append([
                values["word_count"],
                values["complexity_score"],
                values["sentiment"]
            ])

        X = np.array(features)

        y = data["human_persuasiveness_score"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42
        )

        self.model = RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )

        self.model.fit(X_train, y_train)

        predictions = self.model.predict(X_test)

        mse = mean_squared_error(
            y_test,
            predictions
        )

        r2 = r2_score(
            y_test,
            predictions
        )

        print("Model trained successfully.")

        return {
            "mse": float(mse),
            "r2_score": float(r2)
        }

    def predict_score(self, text):

        if self.model is None:
            self.train_model("historical_debates.csv")

        values = self.extract_NLP_features(text)

        features = [[
            values["word_count"],
            values["complexity_score"],
            values["sentiment"]
        ]]

        score = self.model.predict(features)[0]

        score = max(1, min(10, score))

        return float(score)