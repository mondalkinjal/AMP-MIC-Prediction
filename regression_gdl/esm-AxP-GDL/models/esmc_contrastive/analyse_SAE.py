import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer

# Bio and Stats imports
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from scipy.stats import pearsonr

# SAE Lens imports (adjust load method based on your specific sae_lens version)
from sae_lens import SAE
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import shap

import torch.nn as nn
from typing import Dict, List
from torch.utils.data import DataLoader as TorchDataLoader, TensorDataset

import copy
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr
from sklearn.preprocessing import MaxAbsScaler

import os

class DNNRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int] = [256, 64], dropout: float = 0.3):
        super(DNNRegressor, self).__init__()
        #self.layer_norm = nn.LayerNorm(input_dim)
        layers   = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.model = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for layer in self.model:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
#        x = self.layer_norm(x)
        return self.model(x)

class SAEFeatureAnalyzer:
    def __init__(
        self,
        esm_model_path: str = "output/esm-contrastive/esm_checkpoints_epoch_13",
        sae_model_path: str = "sae_output/esm_jumprelu_sae_epoch_13",
        dataset_path: str = "Ecoli_all_sources_partition3.csv",
        batch_size: int = 128,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.device = device
        self.batch_size = batch_size

        print(f"Loading ESM model and tokenizer from {esm_model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(esm_model_path)
        self.model = AutoModelForMaskedLM.from_pretrained(
            esm_model_path, trust_remote_code=True
        ).to(self.device)
        self.model.eval()

        print(f"Loading trained SAE from {sae_model_path}...")
        self.sae = SAE.load_from_disk(path=sae_model_path, device=self.device)
        self.sae.eval()

        print(f"Loading dataset from {dataset_path}...")
        self.df = pd.read_csv(dataset_path)

        self.bio_features = [
            "molecular_weight",
            "isoelectric_point",
            "gravy",        # Hydrophobicity
            "aromaticity"
        ]
    def compute_physicochemical_features(self, sequence: str) -> dict:
        """Computes basic physicochemical properties for a given sequence."""
        # Clean sequence of ambiguous/non-standard amino acids for ProtParam
        clean_seq = sequence.replace('X', '').replace('U', '').replace('B', '').replace('Z', '')
        if len(clean_seq) == 0:
            return {feat: 0.0 for feat in self.bio_features}

        analysis = ProteinAnalysis(clean_seq)
        return {
            "molecular_weight": analysis.molecular_weight(),
            "isoelectric_point": analysis.isoelectric_point(),
            "gravy": analysis.gravy(),
            "aromaticity": analysis.aromaticity()
        }


    def extract_sae_features(self, sequences: list[str]) -> np.ndarray:
        """Runs sequences through ESM, grabs the CLS token, and extracts SAE activations."""
        all_sae_acts = []

        for i in tqdm(range(0, len(sequences), self.batch_size), desc="Extracting SAE features"):
            batch_seqs = sequences[i:i + self.batch_size]

            inputs = self.tokenizer(
                batch_seqs,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                # Get ESM hidden states
                outputs = self.model(**inputs, output_hidden_states=True)
                cls_activations = outputs.hidden_states[-1][:, 0, :]

                # Encode via SAE
                encoded_acts = self.sae.encode(cls_activations)

                # Move to CPU numpy array
                all_sae_acts.append(encoded_acts.cpu().numpy())
        return np.vstack(all_sae_acts)

    def prepare_data(self):
        """Computes bio features and SAE features for all partitions."""
        print("\nComputing physicochemical features...")
        bio_feature_dicts = self.df['sequence'].apply(self.compute_physicochemical_features)

        # Unpack the dictionaries into columns in the dataframe
        for feature in self.bio_features:
            self.df[feature] = [d[feature] for d in bio_feature_dicts]

        # Extract SAE features by partition to avoid memory overflow and maintain order
        self.X_data = {}
        self.y_data = {feat: {} for feat in self.bio_features}
        self.sequence_data = {}

        for partition in [1, 2, 3]:
            part_name = {1: "Train", 2: "Validation", 3: "Test"}[partition]
            print(f"\nProcessing Partition {partition} ({part_name})...")

            part_df = self.df[self.df['partition'] == partition]

            sequences = part_df['sequence'].tolist()

            # SAE Encoded Vectors (X)
            self.sequence_data[partition] = sequences

            self.X_data[partition] = self.extract_sae_features(sequences)

            # Biological Targets (y)
            for feature in self.bio_features:
                self.y_data[feature][partition] = part_df[feature].values
        print("\nScaling input SAE features using MaxAbsScaler to preserve sparsity properties...")


#        if 1 in self.X_data:
            # Fit the transformer on your Training partition (Partition 1)
#            transformer = MaxAbsScaler().fit(self.X_data[1])

            # Transform your splits sequentially using the fitted transformer object
#            self.X_data[1] = transformer.transform(self.X_data[1])

#            if 2 in self.X_data:
#                self.X_data[2] = transformer.transform(self.X_data[2])
#            if 3 in self.X_data:
#                self.X_data[3] = transformer.transform(self.X_data[3])


    def plot_feature_correlation(self, sae_activations, biological_values, feature_name, sae_idx, pcc):
        """Generates and saves a scatter plot of SAE activation vs biological feature."""
        plt.figure(figsize=(8, 6))

        sns.regplot(
            x=biological_values,
            y=sae_activations,
            scatter_kws={'alpha': 0.5, 's': 20},
            line_kws={'color': 'red'}
        )

        # Update title and labels to reflect the swapped axes
        plt.title(f"SAE Feature {sae_idx} Activation vs. {feature_name.replace('_', ' ').title()}\n(Train Pearson r: {pcc:.4f})", fontsize=14)
        plt.xlabel(f"{feature_name.replace('_', ' ').title()}", fontsize=12)
        plt.ylabel(f"SAE Feature {sae_idx} Activation", fontsize=12)

        filename = f"{feature_name}_max_correlated_sae_{sae_idx}_train_data.png"
        plt.tight_layout()
        plt.savefig(filename, dpi=300)
        plt.close()
        print(f"  -> Saved plot to {filename}")


    def analyze_feature_activation_statistics(self, threshold=1e-6):
        print("\n" + "="*50)
        print("SAE FEATURE ACTIVATION STATISTICS")
        print("="*50)

        # Combine all X data
        X_all = []
        for p in [1, 2, 3]:
            if p in self.X_data and self.X_data[p] is not None:
                X_all.append(self.X_data[p])

        if not X_all:
            print("No SAE data found.")
            return

        X = np.vstack(X_all)
        n_sequences, n_features = X.shape

        # Define "active" as activation > threshold
        active_mask = X > threshold

        # 1. How many features are active per sequence?
        active_features_per_sequence = np.sum(active_mask, axis=1)
        print(f"Total Sequences: {n_sequences}")
        print(f"Total Features in Dictionary: {n_features}")
        print(f"\--- Features Active Per Sequence ---")
        print(f"  Mean active features:   {np.mean(active_features_per_sequence):.2f} / {n_features}")
        print(f"  Median active features: {np.median(active_features_per_sequence):.2f}")
        print(f"  Min active features:    {np.min(active_features_per_sequence)}")
        print(f"  Max active features:    {np.max(active_features_per_sequence)}")
        print(f"  L0 norm (sparsity):     {np.mean(active_features_per_sequence):.2f}")

        # 2. What are the most active features and how many times are they active?
        # Number of sequences where each feature is active
        activation_frequency = np.sum(active_mask, axis=0)

        # Mean activation when active
        safe_counts = np.where(activation_frequency == 0, 1, activation_frequency)
        mean_activation_when_active = np.sum(X, axis=0) / safe_counts

        # Dead features
        dead_features = np.sum(activation_frequency == 0)
        print(f"\n--- Feature Usage ---")
        print(f"  Dead features (never active): {dead_features} / {n_features} ({(dead_features/n_features)*100:.2f}%)")
        print(f"  Alive features: {n_features - dead_features}")

        # Top 20 most frequently active features
        top_freq_indices = np.argsort(activation_frequency)[::-1][:2000]
        print(f"\n--- Top 20 Most Frequently Active Features ---")
        print(f"{'Rank':<5} | {'Feature Index':<15} | {'Times Active':<15} | {'% of Sequences':<15} | {'Mean Act (when active)':<25}")
        print("-" * 80)
        for rank, idx in enumerate(top_freq_indices, 1):
            count = activation_frequency[idx]
            pct = (count / n_sequences) * 100
            mean_act = mean_activation_when_active[idx]
            print(f"{rank:<5} | {idx:<15} | {count:<15} | {pct:<13.2f}% | {mean_act:.6f}")

        # Top 20 features with highest average activation value (when active)
        # Filter out features that are active in less than say, 5 sequences to avoid outliers
        valid_for_mean = activation_frequency >= 5
        mean_act_filtered = np.where(valid_for_mean, mean_activation_when_active, -1)
        top_mag_indices = np.argsort(mean_act_filtered)[::-1][:2000]

        print(f"\n--- Top 20 Features with Highest Mean Activation (min 5 sequences) ---")
        print(f"{'Rank':<5} | {'Feature Index':<15} | {'Mean Act (when active)':<25} | {'Times Active':<15}")
        print("-" * 80)
        for rank, idx in enumerate(top_mag_indices, 1):
            if mean_act_filtered[idx] == -1:
                break
            count = activation_frequency[idx]
            mean_act = mean_act_filtered[idx]
            print(f"{rank:<5} | {idx:<15} | {mean_act:<25.6f} | {count}")

    def save_most_frequently_active_feature_files( self, n_features=1000, threshold=1e-6, output_dir="most_frequently_active_feature_sequences"):

        os.makedirs(output_dir, exist_ok=True)
        X_all = np.vstack([
            self.X_data[1],
            self.X_data[2],
            self.X_data[3],
        ])

        activation_frequency = np.sum(X_all > threshold, axis=0)
        top_feature_indices = np.argsort(activation_frequency)[::-1][:n_features]

        split_dirs = {
            1: "train",
            2: "val",
            3: "test",
        }

        for partition, split_name in split_dirs.items():
            split_output_dir = os.path.join(output_dir, split_name)
            os.makedirs(split_output_dir, exist_ok=True)

            X = self.X_data[partition]
            sequences = self.sequence_data[partition]

            for sae_idx in top_feature_indices:
                activations = X[:, sae_idx]

                sorted_indices = np.argsort(activations)[::-1]

#                active_indices = np.where(activations > threshold)[0]
#                sorted_indices = active_indices[np.argsort(activations[active_indices])[::-1]]

                output_path = os.path.join(split_output_dir, f"{sae_idx}.txt")

                with open(output_path, "w", encoding="utf-8") as f:
                    for idx in sorted_indices:
                        f.write(
                            f"{activations[idx]:.8f}\t{sequences[idx]}\n"
                        )
        print(f"Saved top {n_features} SAE feature files to {output_dir}")





    def fit_and_evaluate_dnn(self):
        print("\n" + "="*50)
        print("NON-LINEAR DNN REGRESSION PROBE & SHAP ANALYSIS")
        print("="*70)

        device = 'cuda'
        X_train = self.X_data.get(1)
        X_val   = self.X_data.get(2)
        X_test  = self.X_data.get(3)

        if X_train is None or X_val is None or X_test is None:
            raise ValueError("Missing Train (Partition 1), Validation (Partition 2), or Test (Partition 3) data.")

        input_dim = X_train.shape[1]
        print (input_dim, flush=True)

        split_shap_rankings = {}
        final_test_metrics = {}

        for feature in self.bio_features:
            scaler_y = StandardScaler()

            y_train_raw = self.y_data[feature][1]
            y_val_raw   = self.y_data[feature][2]
            y_test_raw  = self.y_data[feature][3]

            y_train = scaler_y.fit_transform(np.asarray(y_train_raw).reshape(-1, 1)).ravel()
            y_val   = scaler_y.transform(np.asarray(y_val_raw).reshape(-1, 1)).ravel()
            y_test  = scaler_y.transform(np.asarray(y_test_raw).reshape(-1, 1)).ravel()

            train_loader = TorchDataLoader(TensorDataset( torch.FloatTensor(X_train).to(device), torch.FloatTensor(y_train).to(device)), batch_size=32, shuffle=True)
            val_loader = TorchDataLoader(TensorDataset( torch.FloatTensor(X_val).to(device), torch.FloatTensor(y_val).to(device)), batch_size=32, shuffle=False)
            test_loader = TorchDataLoader(TensorDataset( torch.FloatTensor(X_test).to(device), torch.FloatTensor(y_test).to(device)), batch_size=32, shuffle=False)

            regressor = DNNRegressor( input_dim=input_dim, hidden_dims=[256], dropout=0.3).to(device)
            optimizer = torch.optim.Adam(regressor.parameters(), lr=0.001, weight_decay=5e-4)
            criterion = nn.MSELoss()

            best_val_loss = float('inf')
            best_state    = None

            with torch.enable_grad():
                for reg_epoch in range(1, 500):
                    regressor.train()
                    for X_batch, y_batch in train_loader:
                        optimizer.zero_grad()
                        out  = regressor(X_batch).squeeze()
                        loss = criterion(out, y_batch)
        #                print (loss, flush=True)
                        loss.backward()
                        optimizer.step()

                    regressor.eval()
                    val_losses = []
                    with torch.no_grad():
                        for X_batch, y_batch in val_loader:
                            out = regressor(X_batch).squeeze()
                            val_losses.append(criterion(out, y_batch).item())
         #                   print (val_losses, flush=True)
                    val_loss = np.mean(val_losses)

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_state    = copy.deepcopy(regressor.state_dict())
            regressor.load_state_dict(best_state)
            regressor.eval()
            with torch.no_grad():
                test_preds = regressor(torch.FloatTensor(X_test).to(device)).squeeze().cpu().numpy()
            r2     = r2_score(y_test, test_preds)
            pcc, _ = pearsonr(y_test, test_preds)
            mse    = mean_squared_error(y_test, test_preds)
            rmse   = np.sqrt(mse)

            final_test_metrics[feature] = {'R2': r2, 'PCC': pcc}
            print(f"\n>>> [NETWORKS EVALUATION] Final Test Metrics for {feature.upper()} <<<")
            print(f"  Test R² Score: {r2:.4f}")
            print(f"  Test PCC:       {pcc:.4f}")
            print(f"  Test MSE:       {mse:.4f}")
            print(f"  Test RMSE:      {rmse:.4f}")

            print(f"  Running SHAP analysis for {feature.upper()}...")

            bg_indices = np.random.choice(X_train.shape[0], min(1000, X_train.shape[0]), replace=False)
            bg_samples = torch.FloatTensor(X_train[bg_indices]).to(self.device)

            explainer = shap.GradientExplainer(regressor, bg_samples)
            datasets_to_explain = {"Train Dataset (Part 1)": X_train, "Val Dataset (Part 2)": X_val, "Test Dataset (Part 3)": X_test, "Entire Combined Dataset": np.vstack([X_train, X_val, X_test])}

            feature_rankings_by_split = {}

            for split_name, X_split in datasets_to_explain.items():
                print(f"    Evaluating {split_name} via DeepExplainer...")

                # Format to PyTorch tensor
                split_tensor = torch.FloatTensor(X_split).to(self.device)

                # DeepExplainer executes DeepLIFT graph tracing back to background expectations
                shap_values = explainer.shap_values(split_tensor)

                if isinstance(shap_values, list):
                    shap_values = shap_values[0]

                mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
                mean_raw_shap = np.mean(shap_values, axis=0)

                top_indices = np.argsort(mean_abs_shap)[::-1][:5]

                rankings = []
                for rank, idx in enumerate(top_indices, start=1):
                    direction = "Positive Influence" if mean_raw_shap[idx] > 0 else "Negative Influence"
                    print (rank, idx, mean_abs_shap[idx], direction)
                    rankings.append({
                        'rank': rank, 'idx': idx, 'abs_val': mean_abs_shap[idx], 'dir': direction
                    })
                feature_rankings_by_split[split_name] = rankings
            split_shap_rankings[feature] = feature_rankings_by_split

        print("\n" + "="*85)
        print("FINAL RESULTS SUMMARY: SHAP DEEPEXPLAINER ANALYSIS")
        print("="*85)
        for feature in self.bio_features:
            print(f"\nTarget Property: {feature.upper()}")
            print(f"  Performance Metrics -> Test R² Score: {final_test_metrics[feature]['R2']:.4f} | Test PCC: {final_test_metrics[feature]['PCC']:.4f}")
            print(f"  Top Contributing SAE Features Across Splits (DeepLIFT):")

            for split_name, rankings in split_shap_rankings[feature].items():
                print(f"    • {split_name}:")
#                for item in rankings:
#                    print(f"       Rank {item['rank']} | SAE Feature #{item['idx']:4d} | Mean Abs SHAP: {item['abs_val']:.6f} ({item['dir']})")
        print("="*85)

            #for feature in self.bio_features:
            #    print(f"\nTarget Property: {feature.upper()}")
            #    print(f"  Performance Metrics -> Test R² Score: {final_test_metrics[feature]['R2']:.4f} | Test PCC: {final_test_metrics[feature]['PCC']:.4f}")
            #    print(f"  Top Contributing SAE Features Across Splits (DeepLIFT):")

#            for split_name, rankings in split_shap_rankings[feature].items():
#                print(f"    • {split_name}:")
#                for item in rankings:
#                    print(f"       Rank {item['rank']} | SAE Feature #{item['idx']:4d} | Mean Abs SHAP: {item['abs_val']:.6f} ({item['dir']})")
#            print("="*85)



#    def fit_and_evaluate(self):
#        """Fits Linear Regression on Partition 1 and evaluates on Partition 3."""
#        print("\n" + "="*50)
#        print("LINEAR REGRESSION ANALYSIS")
#        print("="*50)

#        X_train = self.X_data.get(1)
#        X_test = self.X_data.get(3)

#        if X_train is None or X_test is None:
#            raise ValueError("Missing Train (Partition 1) or Test (Partition 3) data.")

#        for feature in self.bio_features:
#            scaler_y = StandardScaler()

#            y_train_raw = self.y_data[feature][1]
#            y_test_raw = self.y_data[feature][3]

            # Initialize and fit Linear Regression
#            model = LinearRegression()
#            y_train = scaler_y.fit_transform(np.asarray(y_train_raw).reshape(-1, 1)).ravel()
#            y_test = scaler_y.transform(np.asarray(y_test_raw).reshape(-1, 1)).ravel()

#            model.fit(X_train, y_train)


            # Predict on Test set
#            y_pred_test = model.predict(X_test)

            # Calculate Metrics
#            r2 = r2_score(y_test, y_pred_test)
            # Handle edge cases where predictions are constant (std dev = 0)
#            if np.std(y_pred_test) == 0 or np.std(y_test) == 0:
#                pcc = 0.0
#            else:
#                pcc, _ = pearsonr(y_test, y_pred_test)

            # Find the most influential SAE features
#            coefs = model.coef_
#            max_pos_idx = np.argmax(coefs)
#            max_neg_idx = np.argmin(coefs)
#            max_pos_val = coefs[max_pos_idx]
#            max_neg_val = coefs[max_neg_idx]

#            print(f"\n--- Target Biological Feature: {feature.upper()} ---")
#            print(f"Test R^2 Score: {r2:.4f}")
#            print(f"Test PCC:       {pcc:.4f}")
#            print(f"Top Positive Predictor: SAE Feature #{max_pos_idx} (Coefficient: {max_pos_val:.6f})")
#            print(f"Top Negative Predictor: SAE Feature #{max_neg_idx} (Coefficient: {max_neg_val:.6f})")

#    def calculate_feature_correlations(self):
#        print("\n" + "="*50)
#        print("INDIVIDUAL SAE FEATURE CORRELATIONS (PEARSON r)")
#        print("="*50)

#        for partition in [1, 2, 3]:
#            part_name = {1: "Train", 2: "Validation", 3: "Test"}.get(partition)
#            X = self.X_data.get(partition)

#            if X is None:
#                continue

#            print(f"\n[{part_name.upper()} DATA - Partition {partition}]")

#            for bio_feat in self.bio_features:
#                y = self.y_data[bio_feat][partition]

                # Fast Vectorized Pearson Correlation calculation
                # 1. Mean center the data
#                X_centered = X - np.mean(X, axis=0)
#                y_centered = y - np.mean(y)

                # 2. Compute sums of squares for the denominator
#                ss_X = np.sum(X_centered**2, axis=0)
#                ss_y = np.sum(y_centered**2)

                # Ignore warnings for division by zero (caused by sparse features that are completely 0)

#                denominator = np.sqrt(ss_X * ss_y)
                    # 3. Calculate correlations (dot product of centered vectors divided by denominator)
#                correlations = np.sum(X_centered * y_centered[:, np.newaxis], axis=0) / denominator

                # Replace NaNs (from features that never fired, resulting in 0 variance) with 0.0
 #               correlations = np.nan_to_num(correlations, nan=0.0)

                # Extract the top 3 positive and top 3 negative correlations
#                top_pos_idx = np.argsort(correlations)[-3:][::-1]
#                top_neg_idx = np.argsort(correlations)[:3]

                # Format output
#                pos_str = ", ".join([f"#{idx} (r={correlations[idx]:.4f})" for idx in top_pos_idx])
#                neg_str = ", ".join([f"#{idx} (r={correlations[idx]:.4f})" for idx in top_neg_idx])

#                print(f"  Target: {bio_feat.upper()}")
#                print(f"    Top Positive: {pos_str}")
#                print(f"    Top Negative: {neg_str}")

#                if partition == 1:
#                    max_pos_idx = top_pos_idx[0]
#                    max_r = correlations[max_pos_idx]
#                    top_sae_activations = X[:, max_pos_idx]

#                    self.plot_feature_correlation(
#                        sae_activations=top_sae_activations,
#                        biological_values=y,
#                        feature_name=bio_feat,
#                        sae_idx=max_pos_idx,
#                        pcc=max_r
#                    )



if __name__ == "__main__":
    analyzer = SAEFeatureAnalyzer()
    analyzer.prepare_data()
    analyzer.analyze_feature_activation_statistics()
    analyzer.save_most_frequently_active_feature_files(n_features=1000, threshold=1e-6, output_dir="most_frequently_active_feature_sequences")
#    analyzer.fit_and_evaluate_dnn()
#    analyzer.calculate_feature_correlations()
