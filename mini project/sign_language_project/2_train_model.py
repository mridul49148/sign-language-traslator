import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Load the data collected from step 1
with open('./data.pickle', 'rb') as f:
    data_dict = pickle.load(f)

data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])

# 2. Split data: 80% for training, 20% for testing
x_train, x_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, shuffle=True, stratify=labels
)

# 3. Train the Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train, y_train)

# 4. Test accuracy on unseen test data
y_predict = model.predict(x_test)
score = accuracy_score(y_predict, y_test)

print(f'Model Accuracy: {score * 100:.2f}%')

# 5. Save the trained model to disk
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)

print("Trained model saved to 'model.p'.")