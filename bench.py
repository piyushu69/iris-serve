from time import perf_counter

from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score

from api import X_test, X_train, app, model, y_test, y_train

for clf in (DummyClassifier(strategy="most_frequent").fit(X_train, y_train), model):
    print(
        f'{type(clf).__name__} macro F1: {f1_score(y_test,clf.predict(X_test),average="macro"):.3f}'
    )
times = []
with TestClient(app) as client:
    for i in range(210):
        body = {"measurements": X_test[i % len(X_test)].tolist()}
        start = perf_counter()
        client.post("/predict", json=body).raise_for_status()
        if i >= 10:
            times.append(1000 * (perf_counter() - start))
print(f"In-process p95 over 200 requests: {sorted(times)[189]:.2f} ms")
