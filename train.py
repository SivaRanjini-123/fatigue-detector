from sklearn.ensemble import RandomForestClassifier
import joblib

X = [[10], [200], [15], [300]]
y = [1, 0, 1, 0]

model = RandomForestClassifier()
model.fit(X, y)

joblib.dump(model, "model.pkl")
print("Model trained!")
