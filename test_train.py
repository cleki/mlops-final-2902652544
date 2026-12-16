from sklearn.metrics import f1_score

from train import load_data, split_data, train_model

X, y = load_data()
X_train, X_test, y_train, y_test = split_data(X, y)
model = train_model(X_train, y_train)
pred = model.predict(X_test)


def test_data_shape():
    assert X.shape[1] == 5
    assert X.shape[0] == 10000


def test_no_missing_values():
    assert X.isnull().sum().sum() == 0
    assert y.isnull().sum() == 0


def test_predictions():
    assert len(pred) == len(X_test)
    assert set(pred) <= {0, 1}


def test_f1_score():
    assert f1_score(y_test, pred) >= 0.70
