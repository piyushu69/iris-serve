# Iris Serve

[Piyush Upadhyay](https://github.com/piyushu69) · Python 3.11

I wanted to separate two questions that are easy to confuse. Does the endpoint reproduce the model’s prediction? And is the model right? [The API tests](test_api.py) check the first question on every holdout row. [The benchmark](bench.py) scores the second against the true labels.

A small FastAPI service that trains a standardized logistic regression model at startup using [scikit-learn’s Iris dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html). It uses 120 training rows and a stratified 30-row holdout with seed 42.

## Run locally with Python 3.11

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python bench.py
python -m uvicorn api:app --host 127.0.0.1
```

Open [interactive API docs](http://127.0.0.1:8000/docs) or use a second terminal. Supply sepal length, sepal width, petal length and petal width in centimetres, in that order.

```sh
curl http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"measurements":[5.1,3.5,1.4,0.2]}'
```

Expected response is `{"species":"setosa"}`. Wrong lengths and nonpositive values return HTTP 422.

## Results

[Benchmark output](benchmark.txt) · Macro F1 was 0.933 against a most-frequent baseline of 0.167. Tests compare API predictions to offline predictions on all 30 holdout rows. The timing experiment discards ten warmups and measures 200 sequential requests in process, excluding network and startup time.

One small split cannot establish production accuracy. The model always picks one of three species, even for unfamiliar inputs.

Built with Codex assistance.
