# Measure performance metrics on an arbitrary model

import pandas as pd

from model import Model


class Metrics:

    def __init__(self, model: Model, dataset: pd.DataFrame):
        """Expects a concrete Model instance and a preprocessed dataset"""
        self.model = model
        self.dataset = dataset

    def get_val_accuracy(self, fold: int, quiet: bool = False):
        subset = self._get_val_subset(fold)
        accuracy, correct_count, total_count = self._get_accuracy(self._get_tag_pairs(subset))
        if not quiet:
            print(f"Metrics: accuracy {accuracy:.4f} ({correct_count}/{total_count} tagged correct) on {fold}-th fold")
        return accuracy, correct_count, total_count

    def get_val_macro_f1(self, fold: int, quiet: bool = False):
        subset = self._get_val_subset(fold)
        macro_f1, scores = self._get_macro_f1(self._get_tag_pairs(subset))
        if not quiet:
            print(f"Metrics: Macro-F1 {macro_f1:.4f}")
        return macro_f1, scores

    def get_test_accuracy(self, quiet: bool = False):
        subset = self._get_test_subset()
        accuracy, correct_count, total_count = self._get_accuracy(self._get_tag_pairs(subset))
        if not quiet:
            print(f"Metrics: accuracy {accuracy:.4f} ({correct_count}/{total_count} tagged correct) on test set")
        return accuracy, correct_count, total_count

    def get_test_macro_f1(self, quiet: bool = False):
        subset = self._get_test_subset()
        macro_f1, scores = self._get_macro_f1(self._get_tag_pairs(subset))
        if not quiet:
            print(f"Metrics: Macro-F1 {macro_f1:.4f}")
        return macro_f1, scores

    def get_val_scores(self, fold: int):
        """Accuracy and macro-F1 from a single prediction pass, used during training"""
        pairs = self._get_tag_pairs(self._get_val_subset(fold))
        return self._get_accuracy(pairs)[0], self._get_macro_f1(pairs)[0]


    def _get_val_subset(self, fold: int) -> pd.DataFrame:
        return self.dataset[self.dataset["subset"].eq("train") & self.dataset["fold_id"].eq(fold)]

    def _get_test_subset(self) -> pd.DataFrame:
        return self.dataset[self.dataset["subset"].eq("test")]

    def _get_tag_pairs(self, dataset: pd.DataFrame) -> list:
        """Returns (golden tag, predicted tag) pairs for all tokens in the dataset"""
        pairs = []
        for golden_tags, result in zip(dataset["tokenized_tags"], self.model.predict_batch(dataset["tokenized_text"].tolist())):
            # Error if model returns unexpected length
            if len(result) != len(golden_tags):
                raise Exception("ERROR: Model returned unexpected number of tags")
            pairs += zip(golden_tags, result)
        return pairs

    def _get_accuracy(self, pairs: list):
        correct_count = sum(golden == predicted for golden, predicted in pairs)
        return (correct_count / len(pairs), correct_count, len(pairs))

    def _get_macro_f1(self, pairs: list):
        tag_tp = {}
        tag_fp = {}
        tag_fn = {}
        # Get counts
        for golden, predicted in pairs:
            if golden == predicted:
                tag_tp[golden] = tag_tp.get(golden, 0) + 1
            else:
                tag_fn[golden] = tag_fn.get(golden, 0) + 1
                tag_fp[predicted] = tag_fp.get(predicted, 0) + 1
        # Calculate F1 score for each tag in the golden data, so all models are averaged over the same tags
        scores = {}
        for tag in sorted(set(tag_tp.keys()).union(tag_fn.keys())):
            tp = tag_tp.get(tag, 0)
            fp = tag_fp.get(tag, 0)
            fn = tag_fn.get(tag, 0)
            scores[tag] = (2*tp) / (2*tp + fp + fn)
        # Calculate macro-F1 (arithmetic mean of F1 scores of each class)
        macro_f1 = sum(scores.values()) / len(scores.values())
        return (macro_f1, scores)
