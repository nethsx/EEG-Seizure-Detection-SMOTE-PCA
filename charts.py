import matplotlib.pyplot as plt
import numpy as np

classifiers = ['SVM', 'Random Forest', 'XGBoost']

pipelines = [
    ('results_e1.npy', 'Baseline', '#d9534f'),
    ('results_pipeline_a.npy', 'Pipeline A (SMOTE->PCA)', '#5cb85c'),
    ('results_pipeline_b.npy', 'Pipeline B (PCA->SMOTE)', '#337ab7'),
]


def plot_chart(results, metric, metric_name, filename, ylim_min):
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(classifiers))
    width = 0.25

    for offset, (source, label, color) in enumerate(pipelines, start=-1):
        scores = results[source]
        percentages = [100 * scores[name][metric] for name in classifiers]
        ylim_min = min(ylim_min, min(percentages) - 1)
        bars = ax.bar(x + offset * width, percentages, width, label=label, color=color)
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f'{bar.get_height():.2f}%', ha='center', va='bottom', fontsize=9,
            )

    ax.set_xlabel('Classifier', fontsize=13)
    ax.set_ylabel(f'{metric_name} (%)', fontsize=13)
    ax.set_title(f'{metric_name} Comparison Across Pipelines and Classifiers', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(classifiers, fontsize=12)
    ax.set_ylim(ylim_min, 101)
    ax.legend(fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)
    print(f"{filename} saved.")


if __name__ == '__main__':
    results = {}
    for source, _, _ in pipelines:
        # The training scripts save local metric dictionaries as NumPy objects.
        try:
            results[source] = np.load(source, allow_pickle=True).item()
        except FileNotFoundError:
            raise SystemExit(f"Missing {source}. Run the baseline and both pipelines first.")

    plot_chart(results, 'Recall', 'Seizure Recall', 'chart_recall.png', 85)
    plot_chart(results, 'F1', 'F1 Score', 'chart_f1.png', 88)
    plot_chart(results, 'Accuracy', 'Accuracy', 'chart_accuracy.png', 95)
