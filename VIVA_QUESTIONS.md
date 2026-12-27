# Plant Disease Prediction System — College Viva Questions & Answers

## Part A: Project Presentation Script (2–3 Minutes)

> "Good morning/afternoon. Our project is the **Plant Disease Prediction System**, a hybrid Machine Learning and Deep Learning web application built with Python, TensorFlow/Keras, scikit-learn, Streamlit, and SQLite.
>
> **Problem:** Farmers and gardeners often struggle to identify plant leaf diseases early, which leads to crop loss.
>
> **Solution & Architecture:** We use the PlantVillage dataset with **38 classes** (43,447 training images and 10,858 validation images). First, an uploaded leaf image is validated, resized to 224×224, and passed through a pre-trained **MobileNetV2 CNN** (Chapter 16). MobileNetV2 extracts a **1,280-dimensional feature vector** from its `GlobalAveragePooling2D` layer.
>
> **Hybrid ML Comparison:** Alongside the end-to-end MobileNetV2 CNN, we trained **6 classical ML classifiers** from our textbook syllabus on those 1,280-D features: **KNN** (Ch. 4), **Logistic Regression** (Ch. 5), **Decision Tree / CART** (Ch. 6), **Naive Bayes** (Ch. 8), **LinearSVC** (Ch. 11), and **Random Forest** (Ch. 12).
>
> **Application Features:** In our Streamlit app, users can diagnose leaves, browse the Disease Library, view SQLite-backed Prediction History, inspect Dashboard Analytics, compare all 7 algorithms on live images and validation metrics, and study the ML Textbook Learning guide. Thank you."

---

## Part B: 42 Viva Questions & Short Answers

### Deep Learning, CNN & MobileNetV2 (Chapters 10 & 16)
1. **What is a Convolutional Neural Network (CNN)?**
   A deep learning model designed for images that uses convolutional filters to automatically learn spatial features like edges, textures, and lesions.
2. **How does a CNN relate to an Artificial Neural Network (ANN) from Chapter 10?**
   A CNN is a specialized ANN: it still uses neurons, activation functions (ReLU6, Softmax), and backpropagation, but uses shared-weight convolutional filters instead of fully connected layers for early image processing.
3. **Why did you use MobileNetV2 instead of building a CNN from scratch?**
   MobileNetV2 is lightweight (depthwise separable convolutions) and pre-trained on 1.4M ImageNet images, giving high accuracy with fast CPU/GPU inference (~9.7 MB model).
4. **What is Transfer Learning?**
   Reusing a pre-trained model's learned visual features on a new task (plant leaves) by freezing the base layers and training a new classification head.
5. **What is Feature Extraction in our hybrid pipeline?**
   Passing a 224×224×3 leaf image through MobileNetV2 up to `GlobalAveragePooling2D` to obtain a 1,280-D numerical feature vector for classical ML models.
6. **What is the role of `GlobalAveragePooling2D`?**
   It averages each 7×7 feature map into a single number, compressing 7×7×1280 into a 1,280-D vector and reducing overfitting.
7. **Why do we use Softmax in the CNN output layer?**
   Softmax converts raw logits into 38 probabilities that sum to 1.0, allowing multi-class classification.
8. **What is Dropout and why is it used?**
   Dropout(0.2) randomly turns off 20% of neurons during training to prevent the model from memorizing training images (reduces overfitting).

### Classical ML Algorithms (Chapters 4, 5, 6, 8, 11, 12)
9. **What is K-Nearest Neighbors (KNN)?**
   An instance-based (lazy) algorithm (Ch. 4) that classifies a new leaf by the majority/weighted vote of its K closest neighbors in feature space.
10. **Why did we use distance-weighted KNN (`weights='distance'`)?**
    Closer neighbors in the 1,280-D feature space get a higher vote than farther neighbors, improving accuracy.
11. **What is Logistic Regression?**
    A linear classifier (Ch. 5) that models class probabilities using the logistic/softmax function and cross-entropy loss.
12. **Why is Linear Regression NOT used to predict disease classes?**
    Linear Regression predicts continuous numbers (e.g., yield), whereas plant disease labels are discrete categories (38 classes).
13. **What is a Decision Tree (CART)?**
    A tree-based classifier (Ch. 6) that splits data recursively on feature thresholds to maximize class purity.
14. **What is Entropy in Decision Trees?**
    A measure of disorder or impurity in a node: 0 means all samples belong to one class; higher values mean mixed classes.
15. **What is Information Gain?**
    The reduction in entropy achieved by splitting a dataset on a particular feature. CART uses Gini impurity, which behaves similarly.
16. **What is Naive Bayes?**
    A probabilistic classifier (Ch. 8) based on Bayes' Theorem that assumes features are conditionally independent given the class.
17. **Why is Naive Bayes called "naive"?**
    Because it assumes all 1,280 features are independent of each other, which is rarely true for deep CNN features.
18. **What is a Support Vector Machine (SVM)?**
    A classifier (Ch. 11) that finds the optimal hyperplane maximizing the margin between classes.
19. **Why did we use `LinearSVC` instead of kernel `SVC`?**
    Standard kernel `SVC` is computationally very slow on 43,447 samples × 1,280 features; `LinearSVC` scales linearly and trains in seconds.
20. **What is a Random Forest?**
    An ensemble learning method (Ch. 12) that trains many Decision Trees on bootstrap samples and combines their predictions by majority vote.
21. **What is Bagging (Bootstrap Aggregating)?**
    Training multiple models on random samples drawn with replacement from the training set to reduce variance and overfitting.

### Preprocessing, Evaluation & Overfitting
22. **Why do we fit `StandardScaler` on training data only?**
    To prevent data leakage—validation statistics must never influence training preprocessing.
23. **Why do Decision Trees and Random Forests not require feature scaling?**
    They split on single-feature thresholds, which are invariant to monotonic scaling.
24. **What is Accuracy?**
    The fraction of total predictions that are correct: `(TP + TN) / Total`.
25. **What is Precision?**
    Out of all leaves predicted as a disease, the fraction that actually have that disease: `TP / (TP + FP)`.
26. **What is Recall?**
    Out of all leaves that actually have a disease, the fraction correctly detected: `TP / (TP + FN)`.
27. **What is F1-Score?**
    The harmonic mean of Precision and Recall: `2 × (Precision × Recall) / (Precision + Recall)`.
28. **What is the difference between Macro and Weighted average?**
    Macro average treats all 38 classes equally; Weighted average weights each class by its number of validation images.
29. **What is a Confusion Matrix?**
    A 38×38 table comparing true class labels against predicted labels, showing where classes are confused.
30. **What is Overfitting?**
    When a model memorizes training data (high training accuracy) but performs poorly on unseen validation data.
31. **How did we prevent overfitting in this project?**
    Using data augmentation (flips, rotation, zoom), Dropout(0.2), frozen MobileNetV2 weights, and `max_depth=25` for trees.
32. **What is the difference between Validation Accuracy and Independent Test Accuracy?**
    Validation accuracy is measured on `data/val` used for model selection; independent test accuracy is measured on a completely unseen holdout set.

### System, Streamlit & SQLite
33. **What is Streamlit?**
    An open-source Python framework for building interactive data and ML web applications.
34. **Why do we use `@st.cache_resource` in `app.py`?**
    To load the Keras and scikit-learn models once into memory instead of reloading them on every user interaction.
35. **Why should we NOT retrain models during Streamlit startup?**
    Retraining takes minutes/hours and would freeze the web app; models are trained offline and loaded from disk.
36. **What is SQLite and how is it used here?**
    A lightweight, serverless SQL database (`data/predictions.db`) used to log every diagnosis with timestamp, plant, condition, and confidence.
37. **How does duplicate history protection work?**
    We hash the uploaded image bytes + filename (`make_upload_history_key`) so Streamlit reruns don't log the same upload twice.
38. **What image validation checks does the app perform?**
    It checks file size (≤10 MB), format (JPEG/PNG), image integrity (`Image.verify()`), and dimensions (≤6000 px).
39. **What is Classification vs. Clustering?**
    Classification is supervised (uses 38 labeled classes); Clustering (Ch. 13, e.g., K-Means) is unsupervised and groups unlabeled data.
40. **How many classes and images are in our dataset?**
    38 PlantVillage classes, with 43,447 training images and 10,858 validation images.
41. **What is `class_names.json` used for?**
    It preserves the exact 0–37 index-to-label mapping across training, evaluation, and Streamlit inference.
42. **How are classical models saved to disk?**
    Using `joblib.dump()` in `model/classical/`, separate from the Keras `.keras` model.
