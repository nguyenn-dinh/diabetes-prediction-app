from sklearn.metrics import classification_report


def run_evaluation(model,X_test,y_test):
    y_pred = model.predict(X_test)
    print("\n Bấo cáo hiệu năng mô hình:")
    print(classification_report(y_test,y_pred))
    