"""
ml_learning_ui.py
-----------------
Streamlit view for the "ML Textbook Learning" tab, mapping the Plant Disease
Prediction System to the college Machine Learning textbook syllabus.
"""

import streamlit as st

ALGORITHMS_INFO = [
    {
        "title": "1. K-Nearest Neighbors (KNN)",
        "chapter": "Chapter 4 — Similarity Learning (Instance-Based Learning)",
        "definition": (
            "KNN is a non-parametric, lazy, instance-based learning algorithm that classifies a new data point "
            "based on the majority class (or distance-weighted vote) of its K closest neighbors in the feature space."
        ),
        "working": (
            "1. Store all training feature vectors and their labels.\n"
            "2. For a new leaf image, compute Euclidean distance to all stored 1,280-D MobileNetV2 feature vectors.\n"
            "3. Select the K=5 nearest neighbors.\n"
            "4. Assign the class with the highest distance-weighted vote (closer neighbors have higher weight)."
        ),
        "leaf_example": (
            "If a tomato leaf has yellow-haloed brown spots, its 1,280-D feature vector lies close to stored "
            "Tomato Early Blight vectors, so the 5 nearest neighbors vote for 'Tomato___Early_blight'."
        ),
        "advantages": "Simple to understand, no explicit training phase, naturally handles multi-class (38 classes).",
        "limitations": "Slow inference on large datasets (43,447 training vectors), sensitive to feature scaling and curse of dimensionality.",
        "project_use": "Trained as `KNeighborsClassifier(n_neighbors=5, weights='distance')` on StandardScaler-normalized 1,280-D features.",
    },
    {
        "title": "2. Logistic Regression",
        "chapter": "Chapter 5 — Regression (Classification via Softmax / Multinomial Regression)",
        "definition": (
            "Despite its name, Logistic Regression is a linear classification algorithm that models the probability "
            "of each class using the sigmoid (binary) or softmax (multiclass) function."
        ),
        "working": (
            "1. Compute a linear combination z = W·x + b for each of the 38 classes.\n"
            "2. Apply the softmax function to convert scores into probabilities summing to 1.\n"
            "3. Optimize weights W and bias b by minimizing cross-entropy loss."
        ),
        "leaf_example": (
            "Learns a weight vector for each disease; e.g., high weights on feature dimensions corresponding to "
            "powdery white patches increase the probability of 'Squash___Powdery_mildew'."
        ),
        "advantages": "Fast training and inference, outputs well-calibrated class probabilities, works very well on linearly separable deep features.",
        "limitations": "Assumes linear decision boundaries in feature space; cannot capture complex non-linear interactions without feature engineering.",
        "project_use": "Trained as `LogisticRegression(max_iter=1000)` on StandardScaler-normalized MobileNetV2 features.",
    },
    {
        "title": "3. Decision Tree (CART)",
        "chapter": "Chapter 6 — Decision Tree Learning",
        "definition": (
            "CART (Classification and Regression Trees) builds a binary tree by recursively splitting the dataset "
            "on feature thresholds that maximize class purity (minimize Gini impurity)."
        ),
        "working": (
            "1. At each node, evaluate candidate splits across the 1,280 features.\n"
            "2. Choose the split that gives the largest reduction in Gini impurity (or Entropy/Information Gain).\n"
            "3. Repeat recursively until max_depth=25 or pure leaf nodes are reached."
        ),
        "leaf_example": (
            "Root node might check if feature_412 > 0.85 (lesion texture); if true, branch left toward fungal blights, "
            "else branch right toward healthy or viral classes."
        ),
        "advantages": "Interpretable rule-like structure, requires no feature scaling, handles non-linear boundaries.",
        "limitations": "Prone to overfitting on high-dimensional continuous features (1,280-D), axis-aligned splits can be suboptimal.",
        "project_use": "Trained as `DecisionTreeClassifier(criterion='gini', max_depth=25)` on raw 1,280-D MobileNetV2 features.",
    },
    {
        "title": "4. Naive Bayes (GaussianNB)",
        "chapter": "Chapter 8 — Bayesian Models",
        "definition": (
            "A probabilistic classifier based on Bayes' Theorem that assumes all features are conditionally "
            "independent given the class label ('naive' assumption)."
        ),
        "working": (
            "1. Estimate the mean and variance of each of the 1,280 features for every class.\n"
            "2. For a new leaf, compute the Gaussian likelihood of its features under each class.\n"
            "3. Multiply by class prior probability and pick the class with highest posterior probability."
        ),
        "leaf_example": (
            "Computes the probability of observing a leaf's 1,280 feature values assuming 'Apple___Apple_scab' vs. "
            "'Apple___healthy' and picks the more likely class."
        ),
        "advantages": "Extremely fast training and inference, small memory footprint, works well as a probabilistic baseline.",
        "limitations": "Independence assumption is violated by correlated CNN features, which can hurt accuracy.",
        "project_use": "Trained as `GaussianNB()` on StandardScaler-normalized 1,280-D features.",
    },
    {
        "title": "5. Support Vector Machine (SVM)",
        "chapter": "Chapter 11 — Support Vector Machines",
        "definition": (
            "SVM finds the optimal separating hyperplane between classes by maximizing the margin "
            "(distance between the hyperplane and the nearest training points, called support vectors)."
        ),
        "working": (
            "1. Map features into 1,280-D space.\n"
            "2. Find hyperplanes (one-vs-rest for 38 classes) that maximize the margin while allowing soft-margin slack (C=1.0).\n"
            "3. Classify new leaves based on which side of the hyperplanes they fall."
        ),
        "leaf_example": (
            "Finds a maximum-margin boundary separating 'Potato___Early_blight' from 'Potato___Late_blight' "
            "using the most ambiguous boundary leaf samples as support vectors."
        ),
        "advantages": "Effective in high-dimensional spaces (1,280-D), strong generalization via margin maximization.",
        "limitations": "Standard kernel SVC is computationally expensive on 43k samples; LinearSVC does not natively output probabilities.",
        "project_use": "Trained as `LinearSVC(C=1.0, max_iter=2000)` on StandardScaler-normalized features (chosen over kernel SVC for scalability on 43,447 images).",
    },
    {
        "title": "6. Random Forest",
        "chapter": "Chapter 12 — Ensemble Learning",
        "definition": (
            "Random Forest is a bagging ensemble of multiple Decision Trees trained on bootstrap samples "
            "with random feature subsets at each split, combining their predictions by majority vote."
        ),
        "working": (
            "1. Draw 100 bootstrap samples from the training set.\n"
            "2. Train a CART tree on each sample, considering only a random subset of features at each split.\n"
            "3. Aggregate predictions across all 100 trees (average probabilities / majority vote)."
        ),
        "leaf_example": (
            "100 diverse trees each inspect different subsets of leaf texture/color features; even if a few trees "
            "misclassify a shadowed leaf, the ensemble vote predicts the true disease."
        ),
        "advantages": "Much lower variance and higher accuracy than a single Decision Tree, handles high-dimensional data well.",
        "limitations": "Larger model size on disk, slower inference than linear models.",
        "project_use": "Trained as `RandomForestClassifier(n_estimators=100, max_depth=25)` on 1,280-D MobileNetV2 features.",
    },
    {
        "title": "7. Convolutional Neural Network (MobileNetV2 CNN)",
        "chapter": "Chapter 16 — Deep Learning (and Chapter 10 — Artificial Neural Networks)",
        "definition": (
            "A deep neural network that uses convolutional filters to automatically learn spatial hierarchies "
            "of visual features directly from raw 224×224×3 leaf images."
        ),
        "working": (
            "1. Preprocessing scales pixels from [0, 255] to [-1, 1].\n"
            "2. Frozen MobileNetV2 depthwise-separable convolutions extract edges, spots, and lesion patterns.\n"
            "3. GlobalAveragePooling2D compresses 7×7×1280 maps into a 1,280-D vector.\n"
            "4. Dropout(0.2) + Dense(38, softmax) outputs class probabilities."
        ),
        "leaf_example": (
            "Early layers detect leaf edges and veins; deeper layers detect rust pustules or bacterial spots; "
            "the softmax head outputs e.g. 96.4% confidence for 'Corn___Common_rust'."
        ),
        "advantages": "End-to-end visual feature learning, state-of-the-art accuracy, compact model size (~9.7 MB).",
        "limitations": "Requires GPU/more compute for full training; acts as a black box compared to Decision Trees.",
        "project_use": "Primary image classifier (`model/plant_disease_model.keras`) and 1,280-D feature extractor for all classical ML models.",
    },
]


def render_learning_view() -> None:
    st.subheader("ML Textbook Learning & Viva Guide")
    st.markdown(
        "This section maps our **Plant Disease Prediction System** directly to your college "
        "**Machine Learning Textbook** syllabus, explaining each implemented algorithm and key concepts."
    )

    with st.expander("Core Concepts: Classification vs. Regression vs. Clustering", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Classification (Supervised)**")
            st.write(
                "Predicts a **discrete category** (e.g., 38 plant disease classes). "
                "All 7 models in this project perform classification."
            )
        with c2:
            st.markdown("**Regression (Supervised)**")
            st.write(
                "Predicts a **continuous numerical value** (e.g., crop yield in kg, temperature). "
                "**Why Linear Regression (Ch. 5) is NOT used here:** Disease labels are categorical, not continuous numbers."
            )
        with c3:
            st.markdown("**Clustering (Unsupervised)**")
            st.write(
                "Groups unlabeled data into clusters based on similarity (e.g., K-Means, Ch. 13). "
                "Not used as our primary predictor because PlantVillage provides labeled classes."
            )

    with st.expander("Viva Essentials: CNN, ANN (Ch. 10), Transfer Learning & Hybrid ML", expanded=False):
        st.markdown(
            """
- **How CNN relates to ANN (Chapter 10):** A CNN is a specialized Artificial Neural Network. It uses **neurons (perceptrons)**, **activation functions** (ReLU6 in MobileNetV2, Softmax at the output), and **backpropagation** with gradient descent to update weights—but replaces dense connections in early layers with **convolutional filters** that share weights across image pixels.
- **Transfer Learning:** Reusing a model (MobileNetV2) pre-trained on 1.4M ImageNet images instead of training from scratch. Its frozen convolutional layers already know how to detect edges, textures, and spots.
- **Feature Extraction:** Passing a 224×224×3 leaf image through MobileNetV2 up to `GlobalAveragePooling2D` produces a **1,280-dimensional feature vector** summarizing the leaf's visual appearance.
- **Hybrid ML Pipeline:** Classical algorithms (KNN, Logistic Regression, Decision Tree, Naive Bayes, SVM, Random Forest) cannot directly read raw pixels effectively, so they are trained on these 1,280-D deep features.
            """
        )

    st.markdown("### Implemented Algorithms (Textbook Chapter Mapping)")
    for algo in ALGORITHMS_INFO:
        with st.expander(f"{algo['title']}  —  *{algo['chapter']}*"):
            st.markdown(f"**Definition:** {algo['definition']}")
            st.markdown(f"**Working Principle:**\n{algo['working']}")
            st.markdown(f"**Plant Leaf Example:** {algo['leaf_example']}")
            col_a, col_b = st.columns(2)
            with col_a:
                st.success(f"**Advantages:** {algo['advantages']}")
            with col_b:
                st.warning(f"**Limitations:** {algo['limitations']}")
            st.info(f"**In Our Project:** {algo['project_use']}")
