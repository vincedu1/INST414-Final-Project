import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer, MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
from collections import Counter

np.random.seed(42)

# ----------------------------
# ORIGINAL - COSINE SIMILARITY
# ----------------------------

df = pd.read_csv('movies.csv')
df = df.dropna(subset=['title', 'genre', 'director', 'actors', 'score', 'gross'])
df_original = df.copy()

df['genre'] = df['genre'].str.split('|')
df['actors'] = df['actors'].str.split('|')

mlb_genre = MultiLabelBinarizer()
mlb_actors = MultiLabelBinarizer()
genre_encoded = pd.DataFrame(mlb_genre.fit_transform(df['genre']), columns=mlb_genre.classes_, index=df.index)
actors_encoded = pd.DataFrame(mlb_actors.fit_transform(df['actors']), columns=mlb_actors.classes_, index=df.index)
director_encoded = pd.get_dummies(df['director'])

scaler = MinMaxScaler()
numeric_features = pd.DataFrame(scaler.fit_transform(df[['score', 'gross']]), columns=['score', 'gross'], index=df.index)

features = pd.concat([genre_encoded, actors_encoded, director_encoded, numeric_features], axis=1)

similarity_matrix = cosine_similarity(features)
similarity_df = pd.DataFrame(similarity_matrix, index=df['title'], columns=df['title'])

print(f"Dataset: {len(df)} movies")
print(f"Features: {features.shape[1]} dimensions")
print(f"  - Genres: {genre_encoded.shape[1]}")
print(f"  - Actors: {actors_encoded.shape[1]}")
print(f"  - Directors: {director_encoded.shape[1]}")
print(f"  - Numeric: {numeric_features.shape[1]}")

# ---------------------------------
# EXTENSION 1 - SUPERVISED LEARNING
# ---------------------------------

ml_features = ["title", "director", "score", "gross"]

df_ml = df_original.copy()
df_ml = df_ml[ml_features + ["genre"]].copy()

df_ml["genre"] = df_ml["genre"].str.split("|").apply(lambda x: x[0] if x else "Unknown")

df_ml = df_ml.dropna(subset=["score"])
df_ml["gross"] = df_ml["gross"].fillna(df_ml["gross"].median())
df_ml["director"] = df_ml["director"].fillna("Unknown")
df_ml["genre"] = df_ml["genre"].fillna("Unknown")

print(f"Training dataset: {len(df_ml)} movies")
print(f"Features: title, genre, director, gross")
print(f"Target: score (movie rating)")

X = df_ml[["title", "genre", "director", "gross"]].copy()
y = df_ml["score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training set: {len(X_train)} movies")
print(f"Test set: {len(X_test)} movies")

categorical_cols = ["title", "genre", "director"]
numeric_cols = ["gross"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=50), categorical_cols),
        ("num", "passthrough", numeric_cols)
    ]
)

models_to_test = {
    'Decision Tree': DecisionTreeRegressor(max_depth=12, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42)
}

model_results = {}

for name, model in models_to_test.items():
    print(f"\nTraining {name}...")
    
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    model_results[name] = {
        'pipeline': pipeline,
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'predictions': y_pred
    }
    
    print(f"  Mean Absolute Error: {mae:.4f}")
    print(f"  Root Mean Squared Error: {rmse:.4f}")
    print(f"  R² Score: {r2:.4f}")

best_model_name = min(model_results.keys(), key=lambda k: model_results[k]['mae'])
best_pipeline = model_results[best_model_name]['pipeline']
best_predictions = model_results[best_model_name]['predictions']

print(f"\nBest Model: {best_model_name}")
print(f"MAE: {model_results[best_model_name]['mae']:.4f}")

y_test_reset = y_test.reset_index(drop=True)
y_pred_series = pd.Series(best_predictions).reset_index(drop=True)
X_test_reset = X_test.reset_index(drop=True)
errors = (y_pred_series - y_test_reset).abs()

top5_idx = errors.nlargest(5).index

print("\n" + "="*80)
print("TOP 5 INCORRECT PREDICTIONS")
print("="*80)
for i in top5_idx:
    movie_title = X_test_reset.loc[i, "title"]
    genre = X_test_reset.loc[i, "genre"]
    director = X_test_reset.loc[i, "director"]
    
    print(f"\nMovie:      {movie_title}")
    print(f"Genre:      {genre}")
    print(f"Director:   {director}")
    print(f"Predicted:  {y_pred_series[i]:.2f}")
    print(f"Actual:     {y_test_reset[i]:.2f}")
    print(f"Error:      {errors[i]:.2f}")

if hasattr(best_pipeline.named_steps['model'], 'feature_importances_'):
    print("\n[FEATURE IMPORTANCE ANALYSIS]")

    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    all_feature_names = list(cat_features) + numeric_cols
    
    importances = best_pipeline.named_steps['model'].feature_importances_

    feature_importance_df = pd.DataFrame({
        'feature': all_feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    print("\nTop 20 Most Important Features:")
    print(feature_importance_df.head(20).to_string(index=False))

    plt.figure(figsize=(12, 8))
    top_features = feature_importance_df.head(20)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'], fontsize=9)
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.title(f'Top 20 Features for Predicting Movie Scores ({best_model_name})', 
              fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    print("  → Saved: feature_importance.png")

plt.figure(figsize=(10, 8))
plt.scatter(y_test_reset, y_pred_series, alpha=0.5, s=50)
plt.plot([y_test_reset.min(), y_test_reset.max()], 
         [y_test_reset.min(), y_test_reset.max()], 
         'r--', linewidth=2, label='Perfect Prediction')
plt.xlabel('Actual Score', fontsize=12)
plt.ylabel('Predicted Score', fontsize=12)
plt.title(f'Predicted vs Actual Movie Scores ({best_model_name})', 
          fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('prediction_accuracy.png', dpi=300, bbox_inches='tight')
print("  → Saved: prediction_accuracy.png")

plt.figure(figsize=(12, 6))
x_pos = np.arange(len(model_results))
maes = [model_results[name]['mae'] for name in model_results.keys()]
r2s = [model_results[name]['r2'] for name in model_results.keys()]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.bar(x_pos, maes, color=['#1f77b4', '#ff7f0e'])
ax1.set_ylabel('Mean Absolute Error', fontsize=12)
ax1.set_xlabel('Model', fontsize=12)
ax1.set_title('Model Performance: MAE (Lower is Better)', fontsize=13, fontweight='bold')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(model_results.keys())
ax1.grid(True, alpha=0.3, axis='y')

ax2.bar(x_pos, r2s, color=['#2ca02c', '#d62728'])
ax2.set_ylabel('R² Score', fontsize=12)
ax2.set_xlabel('Model', fontsize=12)
ax2.set_title('Model Performance: R² (Higher is Better)', fontsize=13, fontweight='bold')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(model_results.keys())
ax2.grid(True, alpha=0.3, axis='y')

# ------------------------
# EXTENSION 2 = CLUSTERING
# ------------------------

def find_optimal_k(features, max_k=15):
    """Find optimal number of clusters using elbow method and silhouette score"""
    inertias = []
    silhouette_scores = []
    K_range = range(2, min(max_k + 1, len(features) // 2))
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(features)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(features, labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Number of Clusters (k)', fontsize=12)
    ax1.set_ylabel('Inertia', fontsize=12)
    ax1.set_title('Elbow Method', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(K_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
    ax2.set_xlabel('Number of Clusters (k)', fontsize=12)
    ax2.set_ylabel('Silhouette Score', fontsize=12)
    ax2.set_title('Silhouette Analysis', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('optimal_clusters.png', dpi=300, bbox_inches='tight')
    print("  → Saved: optimal_clusters.png")
    
    optimal_k = K_range[np.argmax(silhouette_scores)]
    print(f"\nOptimal k = {optimal_k} (Silhouette Score: {max(silhouette_scores):.4f})")
    return optimal_k

optimal_k = find_optimal_k(features)

kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(features)

silhouette = silhouette_score(features, cluster_labels)
davies_bouldin = davies_bouldin_score(features, cluster_labels)

print(f"\nClustering Metrics:")
print(f"  Silhouette Score: {silhouette:.4f} (higher is better, range: -1 to 1)")
print(f"  Davies-Bouldin Index: {davies_bouldin:.4f} (lower is better)")

df['cluster'] = cluster_labels

pca = PCA(n_components=2, random_state=42)
features_2d = pca.fit_transform(features)

plt.figure(figsize=(14, 10))
scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], 
                     c=cluster_labels, cmap='tab10', alpha=0.6, s=100, edgecolors='black', linewidth=0.5)
plt.colorbar(scatter, label='Cluster ID')
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
plt.title('Movie Clusters Visualization (PCA Projection)', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('cluster_visualization.png', dpi=300, bbox_inches='tight')
print("  → Saved: cluster_visualization.png")

print("\n" + "="*80)
print("CLUSTER ANALYSIS")
print("="*80)

cluster_stats = []

for cluster_id in sorted(df['cluster'].unique()):
    cluster_movies = df[df['cluster'] == cluster_id]
    
    all_genres = [genre for genres in cluster_movies['genre'] for genre in genres]
    top_genres = Counter(all_genres).most_common(5)

    top_directors = cluster_movies['director'].value_counts().head(3)

    avg_score = cluster_movies['score'].mean()
    avg_gross = cluster_movies['gross'].mean()
    
    cluster_stats.append({
        'Cluster': cluster_id,
        'Size': len(cluster_movies),
        'Avg Score': avg_score,
        'Avg Gross ($M)': avg_gross / 1e6,
        'Top Genre': top_genres[0][0] if top_genres else 'N/A'
    })
    
    print(f"\nCLUSTER {cluster_id} - {len(cluster_movies)} movies")
    print(f"  Top Genres: {', '.join([f'{g}({c})' for g, c in top_genres])}")
    print(f"  Top Directors: {', '.join([f'{d}({c})' for d, c in top_directors.items()])}")
    print(f"  Avg Score: {avg_score:.2f}")
    print(f"  Avg Gross: ${avg_gross/1e6:.1f}M")
    print(f"  Sample Movies: {', '.join(cluster_movies['title'].head(5).tolist())}")

cluster_summary_df = pd.DataFrame(cluster_stats)
print("\n" + cluster_summary_df.to_string(index=False))