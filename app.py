import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

data_file_path = 'placement_dataset.csv'
placement_df = pd.read_csv(data_file_path)

print("Missing values per column:\n", placement_df.isnull().sum())

category_cols = ['Gender', 'HSC_Stream', 'Degree', 'WorkExp', 'MBA_Spec']
for col in category_cols:
    lbl_encoder = LabelEncoder()
    placement_df[col] = lbl_encoder.fit_transform(placement_df[col])

placement_df['Placed'] = placement_df['Placed'].map({'Yes': 1, 'No': 0})

numerical_cols = ['SSC%', 'HSC%', 'Degree%', 'CGPA', 'MBA%', 'Backlogs']
data_scaler = StandardScaler()
placement_df[numerical_cols] = data_scaler.fit_transform(placement_df[numerical_cols])

plt.figure(figsize=(6,4))
sns.countplot(x='Placed', data=placement_df)
plt.title('Placement Status Distribution')
plt.xticks([0,1], ['Not Placed', 'Placed'])
# plt.show()

plt.figure(figsize=(12,10))
correlation_matrix = placement_df.corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Feature Intercorrelation Heatmap')
# plt.show()

target_y = placement_df['Placed']
feature_X = placement_df.drop('Placed', axis=1)

X_train_data, X_test_data, y_train_data, y_test_data = train_test_split(
    feature_X, target_y, test_size=0.2, stratify=target_y, random_state=42
)

ml_models = {
    'LogisticRegression': LogisticRegression(max_iter=2000, random_state=42),
    'RandomForest': RandomForestClassifier(n_estimators=150, random_state=42)
}

best_accuracy = 0
best_model_name = ''
best_classifier = None

for name, model in ml_models.items():
    model.fit(X_train_data, y_train_data)
    y_predictions = model.predict(X_test_data)
    current_acc = accuracy_score(y_test_data, y_predictions)
    
    print(f"{name} Accuracy: {current_acc:.4f}")
    print(classification_report(y_test_data, y_predictions, target_names=['Not Placed','Placed']))
    
    if current_acc > best_accuracy:
        best_accuracy = current_acc
        best_model_name = name
        best_classifier = model

    cm_data = confusion_matrix(y_test_data, y_predictions)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm_data, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Not Placed','Placed'],
                yticklabels=['Not Placed','Placed'])
    plt.title(f'{name} Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    # plt.show()

final_model_to_save = ml_models['RandomForest']
joblib.dump(final_model_to_save, 'final_placement_model.pkl')
print(f"Best model ({best_model_name}) saved as 'final_placement_model.pkl'.")