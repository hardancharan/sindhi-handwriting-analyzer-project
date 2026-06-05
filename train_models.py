import os
import pickle
import json
import warnings
import numpy as np
import torch                       
import torch.nn as nn  
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          Trainer, TrainingArguments, EarlyStoppingCallback)
import scipy.sparse as sp

warnings.filterwarnings("ignore")
os.makedirs("Models/ML",          exist_ok=True)
os.makedirs("Models/DL",          exist_ok=True)
os.makedirs("Models/Transformer", exist_ok=True)
os.makedirs("Models/features",    exist_ok=True)   
os.makedirs("Results",            exist_ok=True)   

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[Device] {DEVICE}")


class MLTrainer:
    """Train, evaluate, save, and load sklearn classifiers."""

    MODELS = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs",
            random_state=42
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5, metric="cosine", algorithm="brute"
        ),
        "Naive Bayes": None,       
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=None, min_samples_split=2,
            random_state=42, n_jobs=-1
        ),
        "SVM": CalibratedClassifierCV(
            LinearSVC(max_iter=2000, C=1.0, random_state=42)
        ),
    }

    def __init__(self, features: dict):
        """features: dict with X_train, X_val, X_test, y_train, y_val, y_test"""
        self.features = features
        self.trained  = {}
        self.results  = {}

    def _build_naive_bayes(self, X_train):
        """Use ComplementNB (handles sparse; works with TF-IDF)."""
        return ComplementNB(alpha=1.0)

    def train_all(self):
        X_tr = self.features["X_train"]
        y_tr = self.features["y_train"]
        X_vl = self.features["X_val"]
        y_vl = self.features["y_val"]

        for name, clf in self.MODELS.items():
            print(f"\n[ML] Training: {name} …")
            if name == "Naive Bayes":
                clf = self._build_naive_bayes(X_tr)

            clf.fit(X_tr, y_tr)
            val_pred = clf.predict(X_vl)
            val_acc  = accuracy_score(y_vl, val_pred)
            print(f"[ML]   Val Accuracy: {val_acc:.4f}")

            self.trained[name] = clf
            self.results[name] = {"val_accuracy": val_acc}

        return self.trained, self.results

    def save_all(self):
        for name, clf in self.trained.items():
            fname = name.lower().replace(" ", "_") + ".pkl"
            path  = f"Models/ML/{fname}"
            with open(path, "wb") as f:
                pickle.dump(clf, f)
            print(f"[ML] Saved → {path}")

    @staticmethod
    def load_model(name: str):
        fname = name.lower().replace(" ", "_") + ".pkl"
        path  = f"Models/ML/{fname}"
        with open(path, "rb") as f:
            return pickle.load(f)

    def predict(self, model_name: str, texts):
        clf = self.trained[model_name]
        tfidf = self.features.get("tfidf_extractor")
        X = tfidf.transform(texts) if tfidf else texts
        return clf.predict(X)


class SindhiEmbeddingDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, seq_len: int = 32):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)  # (N,1,D)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class LSTMClassifier(nn.Module):
    def __init__(self, input_size: int, hidden_size: int,
                 num_layers: int, num_classes: int, bidirectional: bool = False,
                 dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size,
            num_layers=num_layers, batch_first=True,
            bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0
        )
        directions = 2 if bidirectional else 1
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * directions, num_classes)

    def forward(self, x):                        
        out, _ = self.lstm(x)                   
        out = self.dropout(out[:, -1, :])   
        return self.fc(out)


class DLTrainer:
    """Train LSTM / BiLSTM on Word2Vec mean-pooled embeddings."""

    HYPERPARAMS = {
        "hidden_size": 128,
        "num_layers":  2,
        "dropout":     0.3,
        "lr":          1e-3,
        "batch_size":  64,
        "epochs":      15,
    }

    def __init__(self, features: dict, num_classes: int,
                 model_name: str = "LSTM", bidirectional: bool = False):
        self.features      = features
        self.num_classes   = num_classes
        self.model_name    = model_name
        self.bidirectional = bidirectional
        self.input_size    = features["X_train"].shape[1]
        self.history       = {"train_loss": [], "val_loss": [], "val_acc": []}
        self._build_loaders()
        self._build_model()

    def _build_loaders(self):
        hp = self.HYPERPARAMS
        self.train_loader = DataLoader(
            SindhiEmbeddingDataset(self.features["X_train"], self.features["y_train"]),
            batch_size=hp["batch_size"], shuffle=True
        )
        self.val_loader = DataLoader(
            SindhiEmbeddingDataset(self.features["X_val"], self.features["y_val"]),
            batch_size=hp["batch_size"]
        )

    def _build_model(self):
        hp = self.HYPERPARAMS
        self.model = LSTMClassifier(
            input_size=self.input_size,
            hidden_size=hp["hidden_size"],
            num_layers=hp["num_layers"],
            num_classes=self.num_classes,
            bidirectional=self.bidirectional,
            dropout=hp["dropout"],
        ).to(DEVICE)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=hp["lr"])
        
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', patience=2)

    def train(self):
        """Train the deep learning model over specified epochs."""
        hp = self.HYPERPARAMS
        print(f"\n[DL] Training: {self.model_name} on {DEVICE}...")

        for epoch in range(1, hp["epochs"] + 1):
            self.model.train()
            running_loss = 0.0
            
            for inputs, targets in self.train_loader:
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                loss.backward()
                self.optimizer.step()
                
                running_loss += loss.item() * inputs.size(0)
            
            epoch_train_loss = running_loss / len(self.train_loader.dataset)
            epoch_val_loss, epoch_val_acc = self.evaluate()
            
            self.scheduler.step(epoch_val_loss)
            
            self.history["train_loss"].append(epoch_train_loss)
            self.history["val_loss"].append(epoch_val_loss)
            self.history["val_acc"].append(epoch_val_acc)
            
            print(f"Epoch {epoch}/{hp['epochs']} - "
                  f"Train Loss: {epoch_train_loss:.4f} | "
                  f"Val Loss: {epoch_val_loss:.4f} | "
                  f"Val Acc: {epoch_val_acc:.4f}")

    def evaluate(self):
        """Evaluate performance on validation dataset."""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in self.val_loader:
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
