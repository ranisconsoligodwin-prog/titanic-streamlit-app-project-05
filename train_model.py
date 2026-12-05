import joblib
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["pclass", "sex", "age", "fare"]


def main() -> None:
    df = sns.load_dataset("titanic")[["survived"] + FEATURES].copy()
    df["sex"] = (df["sex"] == "female").astype(int)

    X = df[FEATURES]
    y = df["survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        DecisionTreeClassifier(max_depth=4, random_state=42),
    )
    pipeline.fit(X_train, y_train)

    acc = pipeline.score(X_test, y_test)
    joblib.dump(pipeline, "model.joblib")
    print(f"Saved model.joblib (test accuracy: {acc:.3f})")


if __name__ == "__main__":
    main()
