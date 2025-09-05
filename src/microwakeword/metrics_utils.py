import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report


def save_confusion_matrix(y_true, y_pred, class_names, out_dir, prefix="val"):
    """Guarda la matriz de confusión como CSV y PNG."""
    cm = confusion_matrix(y_true, y_pred)
    
    # Guardar en CSV
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_csv_path = f"{out_dir}/{prefix}_confusion_matrix.csv"
    cm_df.to_csv(cm_csv_path)

    # Guardar como imagen
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix - {prefix}")
    cm_img_path = f"{out_dir}/{prefix}_confusion_matrix.png"
    plt.savefig(cm_img_path)
    plt.close()

    return cm_csv_path, cm_img_path


def save_classification_report(y_true, y_pred, class_names, out_dir, prefix="val"):
    """Guarda precision, recall, f1-score por clase en CSV."""
    report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose()
    report_csv_path = f"{out_dir}/{prefix}_classification_report.csv"
    report_df.to_csv(report_csv_path)
    return report_csv_path
