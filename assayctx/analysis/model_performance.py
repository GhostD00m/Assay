from qsprpred.data.sources.papyrus import Papyrus

print(Papyrus)
import statistics
from functools import partial

import pandas as pd
import pystow
from scipy.stats import kendalltau
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error

BERT_DIR = pystow.join("AssayCTX", "bert")
DATA_DIR = pystow.join("AssayCTX", "data")
QSPR_DIR = pystow.join("AssayCTX", "qspr")
FIG_DIR = pystow.join("AssayCTX", "figures")

class NaNR2Score:
    def __call__(self, y_true, y_pred):
        if y_true.ndim == 1:
            y_true = y_true.reshape(-1, 1)
            y_pred = y_pred.reshape(-1, 1)
        scores = []
        for i in range(y_true.shape[1]):
            yt = y_true[:, i]
            yp = y_pred[:, i]
            mask = np.isfinite(yt) & np.isfinite(yp)
            if mask.sum() < 2:
                continue
            scores.append(r2_score(yt[mask], yp[mask]))
        if not scores:
            return np.nan
        return np.mean(scores)

class NaNRMSEScore:
    def __call__(self, y_true, y_pred):
        if y_true.ndim == 1:
            y_true = y_true.reshape(-1, 1)
            y_pred = y_pred.reshape(-1, 1)
        scores = []
        for i in range(y_true.shape[1]):
            yt = y_true[:, i]
            yp = y_pred[:, i]
            mask = np.isfinite(yt) & np.isfinite(yp)
            if mask.sum() == 0:
                continue
            scores.append(np.sqrt(mean_squared_error(yt[mask], yp[mask])))
        if not scores:
            return np.nan
        return np.mean(scores)

class NanKendallTau:
    def __call__(self, y_true, y_pred):
        if y_true.ndim == 1:
            y_true = y_true.reshape(-1, 1)
            y_pred = y_pred.reshape(-1, 1)
        scores = []
        for i in range(y_true.shape[1]):
            yt = y_true[:, i]
            yp = y_pred[:, i]
            mask = np.isfinite(yt) & np.isfinite(yp)
            if mask.sum() < 2:
                continue
            tau, _ = kendalltau(yt[mask], yp[mask], nan_policy='omit', method='asymptotic')
            scores.append(tau)
        if not scores:
            return np.nan
        return np.mean(scores)

if __name__ == "__main__":
    df_full = pd.DataFrame()
    score_func = NanKendallTau()
    scorer_dict = {
        'r2': NaNR2Score(),
        'rmse': NaNRMSEScore(),
        'kt': score_func
    }
    targets = ['slcs']
    splits = ['random', 'scaffold']

    conditions = ["MT"]
    metrics = ['kt']

    for target in targets:
        df_target = pd.DataFrame()
        for split in splits:
            df_metrics = pd.DataFrame()
            for condition in conditions:
                tasks = [None]
                if condition == 'MT':
                    tasks = ['topic_128']
                elif condition == 'descriptor':
                    tasks = ['AFP', 'ABOWS', 'AEMB']
                for task in tasks:
                    for j, metric in enumerate(metrics):
                        scorer = scorer_dict[metric]
                        values = []
                        for i in range(3):
                            name = f'{target}_{condition}{f"_{task}" if task else ""}_{i}{"_scaffold" if split == "scaffold" else ""}_PyBoost_base'
                            assessor = 'ind'
                            df = pd.read_table(
                                QSPR_DIR /
                                f'models/{name}/{name}.{assessor}.tsv').set_index(
                                    'QSPRID')
                            if condition == 'MT':
                                df = df.dropna(axis=1, how='all')
                                print(len(df))
                                labels = [
                                    ele.replace('Label', '') for ele in df.columns
                                    if 'Label' in ele
                                ]
                                predictions = [
                                    ele.replace('Prediction', '') for ele in df.columns
                                    if 'Prediction' in ele
                                ]
                                overlap = list(set(labels) & set(predictions))
                                coef = scorer(
                                    df[[ele + 'Label' for ele in overlap]].values,
                                    df[[ele + 'Prediction' for ele in overlap]].values)
                            else:
                                property_name = 'pchembl_value'
                                coef = scorer(df[f"{property_name}_Label"],
                                            df[f"{property_name}_Prediction"])
                            if metric == 'kt':
                                # No need for coef[0] since we return tau directly
                                pass
                            values.append(coef)
                        mean = "%.2f" % (sum(values) / len(values))
                        try:
                            std = "%.2f" % statistics.stdev(values)
                        except AttributeError:
                            std = 'NaN'
                        if j == 0:
                            df_metrics = pd.concat([
                                df_metrics,
                                pd.DataFrame({metric: [mean], f'{metric}_std': [std]},
                                            index=pd.MultiIndex.from_tuples([
                                                (condition, task),
                                            ]))
                            ],
                                                axis=0)
                        else:
                            df_metrics.loc[pd.MultiIndex.from_tuples([
                                (condition, task),
                            ]), metric] = mean
                            df_metrics.loc[pd.MultiIndex.from_tuples([
                                (condition, task),
                            ]), f'{metric}_std'] = std
            df_metrics['target'] = target
            df_metrics['split'] = split
            df_target = pd.concat([df_target, df_metrics])
            # fig, ax = plt.subplots(layout='constrained', figsize=(8,5))

            # x = np.arange(4)  # the label locations
            # width = 0.2  # the width of the bars
            # multiplier = 0
            # colors = ["#5790fc", "#f89c20", "#e42536", "#964a8b", "#9c9ca1", "#7a21dd"]

            # for i, split in enumerate(splits):
            #     n = i
            #     offset = width * multiplier
            #     rects = ax.bar(x + offset, df_target.loc[df_target.split == split][metrics[0]].values, width, yerr=df_target.loc[df_target.split == split]['r2_std'].values, capsize=2, color=colors[i])
            #     multiplier += 1

            # plt.savefig(FIG_DIR / 'test.png')

            
        df_full = pd.concat([df_full, df_target])
    
    print(df_full)
    df_full.to_csv(DATA_DIR / 'model_performance_metrics_MT_asymptotic.csv')
