# ============================================================
# 🍷 WINE QUALITY PREDICTOR
# Application de prédiction de la qualité du vin avec TensorFlow
# Chargement automatique depuis GitHub
# ============================================================

import io
import os
import tempfile
import warnings

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION DE LA PAGE
# ============================================================

st.set_page_config(
    page_title="Wine Quality Predictor",
    page_icon="🍷",
    layout="wide"
)

DATA_URL = (
    "https://raw.githubusercontent.com/"
    "AlexAlkhatib/wine-quality-classifier/"
    "main/data/winequality.csv"
)

st.title("🍷 Wine Quality Predictor")

st.markdown("""
Bienvenue dans **Wine Quality Predictor** !

Cette application utilise un réseau de neurones artificiels
pour prédire la qualité d'un vin à partir de ses caractéristiques
physico-chimiques.
""")


# ============================================================
# 2. CHARGEMENT ET NETTOYAGE DES DONNÉES
# ============================================================

@st.cache_data(show_spinner=False)
def load_data(url):

    # Détection automatique du séparateur CSV
    df = pd.read_csv(
        url,
        sep=None,
        engine="python"
    )

    # Nettoyage des noms de colonnes
    df.columns = df.columns.astype(str).str.strip()

    # Nettoyage des valeurs vides
    df = df.replace(
        ["", " ", "NULL", "null", "None", "NaN", "nan"],
        np.nan
    )

    # Vérification de la cible
    if "quality" not in df.columns:
        raise ValueError(
            "Le dataset doit contenir une colonne appelée 'quality'."
        )

    # Conversion de la qualité en numérique
    df["quality"] = pd.to_numeric(
        df["quality"],
        errors="coerce"
    )

    # Suppression des lignes sans qualité
    df = df.dropna(
        subset=["quality"]
    ).copy()

    # Suppression des colonnes entièrement vides
    df = df.dropna(
        axis=1,
        how="all"
    )

    if df.empty:
        raise ValueError(
            "Aucune donnée exploitable dans le dataset."
        )

    # Vérification des variables explicatives
    if len(df.columns) < 2:
        raise ValueError(
            "Le dataset doit contenir au moins une caractéristique "
            "et la colonne quality."
        )

    # Nettoyage des colonnes numériques
    for col in df.columns:

        if col == "quality":
            continue

        converted = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        # Si la colonne est essentiellement numérique,
        # on conserve sa conversion numérique.
        non_empty = df[col].notna().sum()

        if non_empty > 0:
            numeric_ratio = converted.notna().sum() / non_empty

            if numeric_ratio >= 0.8:
                df[col] = converted

    # Remplacement des valeurs infinies
    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Suppression des colonnes explicatives entièrement vides
    feature_columns = [
        col for col in df.columns
        if col != "quality"
    ]

    df = df.dropna(
        axis=1,
        how="all"
    )

    if not any(col != "quality" for col in df.columns):
        raise ValueError(
            "Aucune caractéristique exploitable dans le dataset."
        )

    return df.reset_index(drop=True)


# ============================================================
# 3. PRÉPARATION DES DONNÉES
# ============================================================

def fit_preprocessor(X_train):

    """
    Apprend les règles de préparation uniquement sur
    les données d'entraînement.
    """

    X_train = X_train.copy()

    numeric_columns = X_train.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = [
        col for col in X_train.columns
        if col not in numeric_columns
    ]

    # Médianes des variables numériques
    numeric_medians = {}

    for col in numeric_columns:

        X_train[col] = pd.to_numeric(
            X_train[col],
            errors="coerce"
        )

        median = X_train[col].median()

        if pd.isna(median):
            median = 0.0

        numeric_medians[col] = float(median)

        X_train[col] = X_train[col].fillna(median)

    # Valeurs les plus fréquentes des variables catégorielles
    categorical_modes = {}

    for col in categorical_columns:

        X_train[col] = X_train[col].astype("string")

        mode = X_train[col].mode(dropna=True)

        if not mode.empty:
            replacement = str(mode.iloc[0])
        else:
            replacement = "Inconnu"

        categorical_modes[col] = replacement

        X_train[col] = (
            X_train[col]
            .fillna(replacement)
            .astype(str)
        )

    # Encodage des variables catégorielles
    X_train_encoded = pd.get_dummies(
        X_train,
        columns=categorical_columns,
        drop_first=False,
        dtype=float
    )

    feature_columns = X_train_encoded.columns.tolist()

    # Normalisation
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train_encoded
    )

    preprocessing_info = {
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "numeric_medians": numeric_medians,
        "categorical_modes": categorical_modes,
        "feature_columns": feature_columns,
        "scaler": scaler
    }

    return X_train_scaled, preprocessing_info


def transform_features(X, preprocessing_info):

    """
    Applique les règles apprises sur les données d'entraînement.
    """

    X = X.copy()

    numeric_columns = preprocessing_info["numeric_columns"]
    categorical_columns = preprocessing_info["categorical_columns"]

    # Variables numériques
    for col in numeric_columns:

        X[col] = pd.to_numeric(
            X[col],
            errors="coerce"
        )

        X[col] = X[col].replace(
            [np.inf, -np.inf],
            np.nan
        )

        X[col] = X[col].fillna(
            preprocessing_info["numeric_medians"][col]
        )

    # Variables catégorielles
    for col in categorical_columns:

        X[col] = (
            X[col]
            .astype("string")
            .fillna(
                preprocessing_info["categorical_modes"][col]
            )
            .astype(str)
        )

    # Encodage
    X_encoded = pd.get_dummies(
        X,
        columns=categorical_columns,
        drop_first=False,
        dtype=float
    )

    # Aligner les colonnes avec celles de l'entraînement
    X_encoded = X_encoded.reindex(
        columns=preprocessing_info["feature_columns"],
        fill_value=0
    )

    # Normalisation
    X_scaled = preprocessing_info["scaler"].transform(
        X_encoded
    )

    return X_scaled


# ============================================================
# 4. ENTRAÎNEMENT DU RÉSEAU DE NEURONES
# ============================================================

@st.cache_resource(show_spinner=False)
def train_model(url):

    # Charger le dataset
    df = load_data(url)

    # Variables explicatives et cible
    X = df.drop(
        columns=["quality"]
    ).copy()

    y = df["quality"].copy()

    # Encoder les classes de qualité
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    if len(encoder.classes_) < 2:
        raise ValueError(
            "Le dataset doit contenir au moins deux classes de qualité."
        )

    # Vérifier le nombre d'observations
    class_counts = pd.Series(y_encoded).value_counts()

    if class_counts.min() < 2:
        raise ValueError(
            "Chaque classe de qualité doit contenir au moins "
            "deux observations pour effectuer une séparation "
            "entraînement/test stratifiée."
        )

    if len(df) < 10:
        raise ValueError(
            "Le dataset contient trop peu de lignes."
        )

    # --------------------------------------------------------
    # Séparation entraînement / test AVANT normalisation
    # --------------------------------------------------------

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    # --------------------------------------------------------
    # Préparation des données
    # --------------------------------------------------------

    X_train, preprocessing_info = fit_preprocessor(
        X_train_raw
    )

    X_test = transform_features(
        X_test_raw,
        preprocessing_info
    )

    # --------------------------------------------------------
    # Définition du réseau de neurones
    # --------------------------------------------------------

    tf.keras.utils.set_random_seed(42)

    model = tf.keras.Sequential([
        tf.keras.Input(
            shape=(X_train.shape[1],)
        ),

        tf.keras.layers.Dense(
            128,
            activation="relu"
        ),

        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(
            64,
            activation="relu"
        ),

        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(
            len(encoder.classes_),
            activation="softmax"
        )
    ])

    # Compilation
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["sparse_categorical_accuracy"]
    )

    # Arrêt anticipé
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    # --------------------------------------------------------
    # Entraînement
    # --------------------------------------------------------

    history = model.fit(
        X_train,
        y_train,
        epochs=25,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stopping],
        verbose=0
    )

    # --------------------------------------------------------
    # Évaluation
    # --------------------------------------------------------

    test_loss, test_accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    # Prédictions
    probabilities = model.predict(
        X_test,
        verbose=0
    )

    y_pred = np.argmax(
        probabilities,
        axis=1
    )

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    # Matrice de confusion
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=np.arange(len(encoder.classes_))
    )

    # Rapport de classification
    report = classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(encoder.classes_)),
        target_names=[
            str(c) for c in encoder.classes_
        ],
        zero_division=0
    )

    return (
        df,
        model,
        preprocessing_info,
        encoder,
        history,
        X_test,
        y_test,
        y_pred,
        accuracy,
        test_loss,
        cm,
        report,
        X_train_raw
    )


# ============================================================
# 5. CHARGEMENT AUTOMATIQUE DU DATASET
# ============================================================

st.sidebar.header("📂 Source des données")

st.sidebar.success(
    "Dataset chargé automatiquement depuis GitHub."
)

# ============================================================
# 6. ENTRAÎNEMENT DU MODÈLE
# ============================================================

try:

    with st.spinner(
        "Chargement des données et entraînement du réseau de neurones..."
    ):

        (
            dataset,
            model,
            preprocessing_info,
            encoder,
            history,
            X_test,
            y_test,
            y_pred,
            accuracy,
            test_loss,
            cm,
            report,
            X_train_raw
        ) = train_model(DATA_URL)

except Exception as e:

    st.error(
        f"Une erreur est survenue : {e}"
    )

    st.info(
        "Vérifie que le dépôt GitHub est accessible, que le fichier "
        "winequality.csv existe et que la colonne quality est présente. "
        "Vérifie également que les classes de qualité contiennent "
        "suffisamment d'observations."
    )

    st.stop()


# ============================================================
# 7. MENU DE NAVIGATION
# ============================================================

st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Accueil",
        "Exploration des données",
        "Visualisations",
        "Performance du modèle",
        "Prédiction de la qualité",
        "Téléchargement"
    ],
    key="main_navigation"
)


# ============================================================
# 8. ACCUEIL
# ============================================================

if menu == "Accueil":

    st.header("🏠 Tableau de bord")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Nombre de vins",
        len(dataset)
    )

    col2.metric(
        "Nombre de caractéristiques",
        len(preprocessing_info["feature_columns"])
    )

    col3.metric(
        "Nombre de classes",
        dataset["quality"].nunique()
    )

    st.markdown("---")

    st.subheader("Présentation du projet")

    st.write("""
    Le but de ce projet est de prédire la qualité d'un vin
    à partir de ses caractéristiques physico-chimiques.

    Le modèle utilise un réseau de neurones artificiels composé de :

    - Une couche d'entrée.
    - Une couche cachée de 128 neurones avec activation ReLU.
    - Une couche Dropout de 30 %.
    - Une deuxième couche cachée de 64 neurones.
    - Une deuxième couche Dropout de 20 %.
    - Une couche de sortie Softmax pour prédire la classe de qualité.

    Les données sont nettoyées, encodées et normalisées avant
    l'entraînement du réseau de neurones.
    """)

    st.info(
        "Le modèle prédit une classe de qualité présente dans le dataset. "
        "Il ne réalise pas une évaluation officielle ou une dégustation du vin."
    )

    st.success(
        "Le dataset est chargé automatiquement depuis GitHub."
    )


# ============================================================
# 9. EXPLORATION DES DONNÉES
# ============================================================

elif menu == "Exploration des données":

    st.header("🔎 Exploration des données")

    col1, col2 = st.columns(2)

    col1.metric(
        "Nombre de lignes",
        dataset.shape[0]
    )

    col2.metric(
        "Nombre de colonnes",
        dataset.shape[1]
    )

    st.subheader("Aperçu du dataset")

    st.dataframe(
        dataset.head(10),
        use_container_width=True
    )

    st.subheader("Types des variables")

    info_df = pd.DataFrame({
        "Colonne": dataset.columns,
        "Type": dataset.dtypes.astype(str).values
    })

    st.dataframe(
        info_df,
        use_container_width=True
    )

    st.subheader("Statistiques descriptives")

    st.dataframe(
        dataset.describe(include="all").T,
        use_container_width=True
    )

    st.subheader("Valeurs manquantes")

    missing = dataset.isna().sum().reset_index()

    missing.columns = [
        "Colonne",
        "Valeurs manquantes"
    ]

    st.dataframe(
        missing,
        use_container_width=True
    )

    st.subheader("Répartition des classes")

    class_distribution = (
        dataset["quality"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    class_distribution.columns = [
        "Qualité",
        "Nombre de vins"
    ]

    st.dataframe(
        class_distribution,
        use_container_width=True
    )


# ============================================================
# 10. VISUALISATIONS
# ============================================================

elif menu == "Visualisations":

    st.header("📊 Visualisations")

    # --------------------------------------------------------
    # Distribution de la qualité
    # --------------------------------------------------------

    st.subheader("Distribution de la qualité des vins")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.countplot(
        data=dataset,
        x="quality",
        ax=ax
    )

    ax.set_xlabel("Qualité")
    ax.set_ylabel("Nombre de vins")

    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # Répartition des types de vin
    # --------------------------------------------------------

    if "type" in dataset.columns:

        st.subheader("Répartition des types de vin")

        fig, ax = plt.subplots(figsize=(7, 4))

        dataset["type"].value_counts().plot.pie(
            autopct="%1.1f%%",
            ax=ax
        )

        ax.set_ylabel("")

        st.pyplot(fig)
        plt.close(fig)

    # --------------------------------------------------------
    # Corrélations
    # --------------------------------------------------------

    st.subheader(
        "Corrélation des caractéristiques avec la qualité"
    )

    numeric_data = dataset.select_dtypes(
        include=np.number
    )

    correlations = numeric_data.corrwith(
        dataset["quality"]
    ).sort_values(ascending=False)

    correlations = correlations.drop(
        "quality",
        errors="ignore"
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    correlations.plot.bar(ax=ax)

    ax.set_xlabel("Caractéristiques")
    ax.set_ylabel("Corrélation avec la qualité")

    ax.tick_params(
        axis="x",
        rotation=45
    )

    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # Matrice de corrélation
    # --------------------------------------------------------

    st.subheader("Matrice de corrélation")

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        numeric_data.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)


# ============================================================
# 11. PERFORMANCE DU MODÈLE
# ============================================================

elif menu == "Performance du modèle":

    st.header("🤖 Performance du réseau de neurones")

    col1, col2 = st.columns(2)

    col1.metric(
        "Accuracy sur le test",
        f"{accuracy * 100:.2f}%"
    )

    col2.metric(
        "Test Loss",
        f"{test_loss:.4f}"
    )

    st.markdown("---")

    # --------------------------------------------------------
    # Courbes d'apprentissage
    # --------------------------------------------------------

    st.subheader("Évolution de l'entraînement")

    history_df = pd.DataFrame(
        history.history
    )

    history_df["Epoch"] = range(
        1,
        len(history_df) + 1
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 4)
    )

    axes[0].plot(
        history_df["Epoch"],
        history_df["loss"],
        label="Training Loss"
    )

    axes[0].plot(
        history_df["Epoch"],
        history_df["val_loss"],
        label="Validation Loss"
    )

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(
        history_df["Epoch"],
        history_df["sparse_categorical_accuracy"],
        label="Training Accuracy"
    )

    axes[1].plot(
        history_df["Epoch"],
        history_df["val_sparse_categorical_accuracy"],
        label="Validation Accuracy"
    )

    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # Matrice de confusion
    # --------------------------------------------------------

    st.subheader("Matrice de confusion")

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=encoder.classes_,
        yticklabels=encoder.classes_,
        ax=ax
    )

    ax.set_xlabel("Qualité prédite")
    ax.set_ylabel("Qualité réelle")

    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # Rapport de classification
    # --------------------------------------------------------

    st.subheader("Rapport de classification")

    st.code(report)

    st.caption(
        "Les résultats sont calculés sur un ensemble de test distinct "
        "des données utilisées pour entraîner le modèle."
    )


# ============================================================
# 12. PRÉDICTION D'UN NOUVEAU VIN
# ============================================================

elif menu == "Prédiction de la qualité":

    st.header("🍷 Prédire la qualité d'un vin")

    st.write("""
    Renseignez les caractéristiques physico-chimiques du vin
    pour obtenir une prédiction.
    """)

    feature_df = dataset.drop(
        columns=["quality"]
    )

    numeric_columns = preprocessing_info["numeric_columns"]
    categorical_columns = preprocessing_info["categorical_columns"]

    with st.form("wine_prediction_form"):

        st.subheader("Caractéristiques du vin")

        new_values = {}

        # ----------------------------------------------------
        # Champs numériques
        # ----------------------------------------------------

        numeric_inputs = st.columns(2)

        for i, col in enumerate(numeric_columns):

            default_value = preprocessing_info["numeric_medians"][col]

            with numeric_inputs[i % 2]:

                new_values[col] = st.number_input(
                    col,
                    value=float(default_value),
                    format="%.4f"
                )

        # ----------------------------------------------------
        # Champs catégoriels
        # ----------------------------------------------------

        for col in categorical_columns:

            categories = sorted(
                feature_df[col]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            if categories:

                new_values[col] = st.selectbox(
                    col,
                    categories
                )

            else:

                new_values[col] = (
                    preprocessing_info["categorical_modes"][col]
                )

        submitted = st.form_submit_button(
            "🔍 Prédire la qualité",
            use_container_width=True
        )

    if submitted:

        # Construire le nouveau vin
        new_wine = pd.DataFrame(
            [new_values],
            columns=feature_df.columns
        )

        # Appliquer exactement le même prétraitement
        new_wine_scaled = transform_features(
            new_wine,
            preprocessing_info
        )

        # Obtenir les probabilités
        probabilities = model.predict(
            new_wine_scaled,
            verbose=0
        )[0]

        # Classe prédite
        predicted_index = int(
            np.argmax(probabilities)
        )

        predicted_quality = encoder.inverse_transform(
            [predicted_index]
        )[0]

        confidence = float(
            probabilities[predicted_index]
        )

        st.markdown("---")

        st.subheader("Résultat de la prédiction")

        st.success(
            f"Qualité prédite : {predicted_quality}"
        )

        st.metric(
            "Confiance du modèle pour cette classe",
            f"{confidence * 100:.2f}%"
        )

        st.progress(confidence)

        # Probabilités de toutes les classes
        st.subheader("Probabilités par classe")

        probability_df = pd.DataFrame({
            "Qualité": encoder.classes_,
            "Probabilité (%)": probabilities * 100
        })

        st.dataframe(
            probability_df,
            use_container_width=True
        )

        st.caption(
            "La confiance affichée correspond à la probabilité estimée "
            "par le réseau de neurones. Elle ne garantit pas la qualité "
            "réelle du vin."
        )


# ============================================================
# 13. TÉLÉCHARGEMENT
# ============================================================

elif menu == "Téléchargement":

    st.header("📥 Télécharger les fichiers")

    # --------------------------------------------------------
    # Dataset nettoyé
    # --------------------------------------------------------

    st.subheader("Dataset nettoyé")

    csv_data = dataset.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="Télécharger le dataset CSV",
        data=csv_data,
        file_name="winequality_cleaned.csv",
        mime="text/csv"
    )

    st.markdown("---")

    # --------------------------------------------------------
    # Modèle TensorFlow
    # --------------------------------------------------------

    st.subheader("Modèle TensorFlow")

    if st.button("Préparer le modèle à télécharger"):

        with st.spinner("Préparation du modèle..."):

            try:

                with tempfile.TemporaryDirectory() as temp_dir:

                    model_path = os.path.join(
                        temp_dir,
                        "wine_quality_model.keras"
                    )

                    model.save(model_path)

                    with open(model_path, "rb") as file:
                        model_bytes = file.read()

                st.download_button(
                    label="Télécharger le modèle .keras",
                    data=model_bytes,
                    file_name="wine_quality_model.keras",
                    mime="application/octet-stream"
                )

            except Exception as error:

                st.error(
                    f"Erreur lors de la sauvegarde : {error}"
                )

    st.info(
        "Le fichier .keras contient le réseau de neurones entraîné. "
        "Pour reproduire les prédictions, conserve également les "
        "informations de prétraitement des variables."
    )


# ============================================================
# 14. PIED DE PAGE
# ============================================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "Wine Quality Predictor"
)

st.sidebar.caption(
    "Deep Learning — TensorFlow"
)