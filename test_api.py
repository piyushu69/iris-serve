import unittest

from fastapi.testclient import TestClient

from api import X_test, app, data, model


class TestAPI(unittest.TestCase):
    def test_parity(self):
        with TestClient(app) as client:
            for row, pred in zip(X_test, model.predict(X_test)):
                response = client.post("/predict", json={"measurements": row.tolist()})
                self.assertEqual(response.json(), {"species": data.target_names[pred]})

    def test_invalid(self):
        with TestClient(app) as client:
            for x in [[], [1, 2, 3], [1, 2, 3, 0], [1, 2, 3, -1], [1, 2, 3, "nan"]]:
                self.assertEqual(
                    client.post("/predict", json={"measurements": x}).status_code, 422
                )
