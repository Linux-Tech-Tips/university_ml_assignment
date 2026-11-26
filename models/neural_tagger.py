# Base class for the neural network taggers (BiLSTM and Transformer) with shared training and prediction

import os
# needs to be set before CUDA is initialised for deterministic matrix multiplication on the GPU
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import math
import random

import numpy as np
import pandas as pd
import torch
from torch import nn

from model import Model
from vocab import Vocab
from metrics import Metrics

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TAG_PAD = -100
DEFAULT_SEED = 261110

EVAL_BATCH_SIZE = 256
# number of batches sorted by sentence length together when bucketing
BUCKET_POOL = 50


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed) # also seeds the GPU
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


class EncodedDataset:
    """Token and tag IDs of all sentences stored back to back in two flat tensors on the device, to build batches from"""

    def __init__(self, sentences: list[list[str]], tags: list[list[str]] | None, vocab: Vocab):
        self.tokens = torch.tensor([vocab.get_token_id(x) for sentence in sentences for x in sentence], device=DEVICE)
        if tags is not None:
            self.tags = torch.tensor([vocab.get_tag_id(x) for sentence in tags for x in sentence], device=DEVICE)
        else:
            self.tags = torch.zeros_like(self.tokens)
        self.lengths = torch.tensor([len(x) for x in sentences]) # kept on CPU, as the LSTM needs them there
        self.offsets = (torch.cumsum(self.lengths, 0) - self.lengths).to(DEVICE)

    def get_batch(self, indices: torch.Tensor):
        # gather the tokens of each sentence into a padded (batch, max_length) tensor
        lengths = self.lengths[indices]
        positions = torch.arange(int(lengths.max()), device=DEVICE).unsqueeze(0)
        is_token = positions < lengths.to(DEVICE).unsqueeze(1)
        flat = (self.offsets[indices.to(DEVICE)].unsqueeze(1) + positions).clamp(max=len(self.tokens) - 1)
        return self.tokens[flat].masked_fill(~is_token, 0), self.tags[flat].masked_fill(~is_token, TAG_PAD), lengths

    def get_train_batches(self, batch_size: int, generator: torch.Generator):
        # bucketing - shuffle, then sort pools of sentences by length so that batches contain little padding
        shuffled = torch.randperm(len(self.lengths), generator=generator)
        batches = []
        for pool in shuffled.split(batch_size * BUCKET_POOL):
            batches += pool[torch.argsort(self.lengths[pool], stable=True)].split(batch_size)
        return [batches[i] for i in torch.randperm(len(batches), generator=generator).tolist()]

    def get_eval_batches(self):
        return torch.argsort(self.lengths, stable=True).split(EVAL_BATCH_SIZE)


class NeuralTagger(Model):
    """Subclasses call this constructor first, then create their network as self.model"""

    def __init__(self, dataset: pd.DataFrame, excluded_fold: int = -1, learning_rate: float = 10**(-3), weight_decay: float = 0.0,
                 batch_size: int = 64, warmup_steps: int = 200, clip_norm: float | None = 1.0, seed: int = DEFAULT_SEED):
        # Excluding test and optionally fold data from vocabulary to prevent leakage
        self.vocab = Vocab(NeuralTagger.get_train_data(dataset, excluded_fold))
        self.excluded_fold = excluded_fold
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.warmup_steps = warmup_steps
        self.clip_norm = clip_norm
        self.seed = seed
        seed_everything(seed) # same initial weights for the same seed

    @staticmethod
    def get_train_data(dataset: pd.DataFrame, excluded_fold: int = -1) -> pd.DataFrame:
        train_data = dataset[dataset["subset"].eq("train")]
        return train_data[train_data["fold_id"].ne(excluded_fold)] if excluded_fold >= 0 else train_data

    def forward_pass(self, inputs: list) -> list:
        return self.predict_batch([inputs])[0]

    @torch.no_grad()
    def predict_batch(self, sentences: list[list[str]]) -> list[list[str]]:
        self.model.eval()
        data = EncodedDataset(sentences, None, self.vocab)
        results = [None] * len(sentences)
        for indices in data.get_eval_batches():
            tokens, _, lengths = data.get_batch(indices)
            output_ids = self.model(tokens, lengths).argmax(-1).tolist() # one GPU transfer per batch
            for i, ids, length in zip(indices.tolist(), output_ids, lengths.tolist()):
                results[i] = [self.vocab.tags[x] for x in ids[:length]]
        return results

    def fit(self, dataset: pd.DataFrame, epochs: int, fraction: float = 1.0, fold: int = -1, patience: int | None = None, verbose: bool = True):
        """Trains excluding and validating on the given fold, or on the whole train set without validation if fold is -1.
        Returns the best epoch with its validation scores and the history of all epochs."""
        if fold != self.excluded_fold:
            raise ValueError("Model has to be created with excluded_fold equal to the fitted fold, to prevent vocabulary leakage")

        # Optionally reduce fraction of training data for quicker debugging
        dataset_frac = dataset[dataset["subset"].eq("train")]
        if fraction < 1.0:
            dataset_frac = dataset_frac.sample(frac=fraction, random_state=self.seed)
        train_set = self.get_train_data(dataset_frac, fold)
        train_data = EncodedDataset(train_set["tokenized_text"].tolist(), train_set["tokenized_tags"].tolist(), self.vocab)
        metrics = Metrics(self, dataset_frac) if fold >= 0 else None

        seed_everything(self.seed) # dropout shouldn't depend on anything run since creating the model
        loss_fn = nn.CrossEntropyLoss(ignore_index=TAG_PAD)
        optimizer = self._get_optimizer()
        # linear learning rate warmup, then constant
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / max(1, self.warmup_steps)))
        generator = torch.Generator().manual_seed(self.seed)

        history = []
        best = None
        for epoch in range(1, epochs + 1):
            loss = self._train_epoch(train_data, loss_fn, optimizer, scheduler, generator)
            result = {"epoch": epoch, "train_loss": loss, "accuracy": None, "macro_f1": None}
            if metrics is not None:
                result["accuracy"], result["macro_f1"] = metrics.get_val_scores(fold)
            history.append(result)
            if verbose:
                scores = f", accuracy {result['accuracy']:.4f}, macro-F1 {result['macro_f1']:.4f}" if metrics else ""
                print(f"Model Log: Epoch {epoch}/{epochs} - loss {loss:.4f}{scores}")
            if not math.isfinite(loss): # diverged
                break
            # early stopping on macro-F1, then accuracy
            if metrics is not None:
                if best is None or (result["macro_f1"], result["accuracy"]) > (best["macro_f1"], best["accuracy"]):
                    best = result
                elif patience is not None and epoch - best["epoch"] >= patience:
                    break
        self.model.eval()
        best = best or {"epoch": None, "accuracy": None, "macro_f1": None}
        return {"best_epoch": best["epoch"], "accuracy": best["accuracy"], "macro_f1": best["macro_f1"], "history": history}

    def _train_epoch(self, data: EncodedDataset, loss_fn, optimizer, scheduler, generator) -> float:
        self.model.train()
        batches = data.get_train_batches(self.batch_size, generator)
        total_loss = torch.zeros((), device=DEVICE)
        for indices in batches:
            tokens, tags, lengths = data.get_batch(indices)
            prediction = self.model(tokens, lengths)
            loss = loss_fn(prediction.reshape(-1, prediction.size(-1)), tags.reshape(-1))
            loss.backward()
            if self.clip_norm is not None:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.detach() # summed on GPU, reading it every step would wait for the GPU
        return total_loss.item() / len(batches)

    def _get_optimizer(self):
        # no weight decay on biases, norms and embeddings (rare words would be shrunk on every step)
        embeddings = {id(x.weight) for x in self.model.modules() if isinstance(x, nn.Embedding)}
        decayed = [x for x in self.model.parameters() if x.dim() >= 2 and id(x) not in embeddings]
        not_decayed = [x for x in self.model.parameters() if x.dim() < 2 or id(x) in embeddings]
        return torch.optim.AdamW([{"params": decayed, "weight_decay": self.weight_decay},
                                  {"params": not_decayed, "weight_decay": 0.0}], lr=self.learning_rate)
