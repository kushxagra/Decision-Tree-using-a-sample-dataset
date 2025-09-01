# Importing libraries
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

# Load drug200.csv dataset
# IMPORTANT: Ensure 'drug200.csv' is in the same directory as this Python script,
# or provide the full path to the file.
try:
    df = pd.read_csv('drug200.csv')
except FileNotFoundError:
    print("Error: 'drug200.csv' not found. Please ensure the CSV file is in the correct path.")
    exit() # Exit if the file is not found

# Encode categorical features
# Using separate LabelEncoders for each column to prevent potential issues
# with shared state if they were to be used incorrectly or re-fitted.
le_sex = LabelEncoder()
le_bp = LabelEncoder()
le_cholesterol = LabelEncoder()
le_drug = LabelEncoder() # For the target variable

df['Sex'] = le_sex.fit_transform(df['Sex'])
df['BP'] = le_bp.fit_transform(df['BP'])
df['Cholesterol'] = le_cholesterol.fit_transform(df['Cholesterol'])
df['Drug'] = le_drug.fit_transform(df['Drug']) # Target variable encoding

# Features and target
X = df.drop('Drug', axis=1)
y = df['Drug']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train decision tree classifier
# Using 'gini' criterion and a max_depth of 3 for interpretability
clf = DecisionTreeClassifier(criterion='gini', max_depth=3, random_state=42)
clf.fit(X_train, y_train)

# Predict on the test set
y_pred = clf.predict(X_test)

# --- Model Evaluation ---

# 1. Accuracy Score
print("Accuracy:", accuracy_score(y_test, y_pred))

# 2. Classification Report
# Provides precision, recall, f1-score, and support for each class
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 3. Confusion Matrix
# This shows the number of correct and incorrect predictions made by the classifier
# compared to the actual outcomes (target values).
cm = confusion_matrix(y_test, y_pred)

# Get the actual class names (e.g., 'DrugA', 'DrugB') for display labels
# We sort y.unique() to ensure the order matches how LabelEncoder assigns integers
class_names = le_drug.inverse_transform(sorted(y.unique()))

print("\nConfusion Matrix (Raw Data):\n", cm)

# Plotting the Confusion Matrix for better visualization
plt.figure(figsize=(8, 6)) # Set figure size for clarity
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap=plt.cm.Blues) # Use a blue colormap
plt.title("Confusion Matrix for Decision Tree Classifier")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show() # Display the plot

# --- Plotting the Decision Tree ---
plt.figure(figsize=(15, 10)) # Adjust figure size for better readability of the tree
plot_tree(
    clf,
    feature_names=X.columns.tolist(), # Feature names for tree nodes
    class_names=[str(cls) for cls in class_names], # Class names for leaf nodes
    filled=True, # Fill nodes with colors to indicate majority class
    rounded=True, # Use rounded box shapes for nodes
    fontsize=10 # Adjust font size for better readability
)
plt.title("Decision Tree Trained on drug200 Dataset")
plt.show() # Display the decision tree plot
