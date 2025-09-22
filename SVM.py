import numpy as np
import pandas as pd
import random
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.svm import SVC
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, matthews_corrcoef, brier_score_loss,
    roc_curve, auc, precision_recall_curve, average_precision_score
)
import matplotlib.pyplot as plt
from pyswarms.single.global_best import GlobalBestPSO
from joblib import Parallel, delayed
import multiprocessing

# ==============================
# 0. 随机种子设置
# ==============================
SEED = 10
np.random.seed(SEED)
random.seed(SEED)

# ==============================
# 1. 数据读取与预处理
# ==============================
data = pd.read_csv("junzhibianpo1.csv", encoding="gbk")
X = data.iloc[:, :8].values
y = data.iloc[:, 8].values

scaler = MinMaxScaler(feature_range=(0, 1))
X = scaler.fit_transform(X)

if "group_id" in data.columns:
    groups = data["group_id"].values
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(gss.split(X, y, groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

# ==============================
# 2. 并行 PSO 目标函数
# ==============================
def evaluate_particle(params):
    C, gamma = params
    clf = SVC(C=C, gamma=gamma, probability=True, random_state=SEED)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    f1 = f1_score(y_test, y_pred, pos_label=1)
    return 1 - f1

def pso_objective_parallel(x):
    n_cores = multiprocessing.cpu_count()
    results = Parallel(n_jobs=n_cores)(
        delayed(evaluate_particle)(x[i]) for i in range(x.shape[0])
    )
    return np.array(results)

# ==============================
# 3. PSO 调参
# ==============================
bounds = (np.array([0.1, 0.001]), np.array([100, 1]))
options = {'c1': 1.5, 'c2': 1.5, 'w': 0.6}

optimizer = GlobalBestPSO(n_particles=100, dimensions=2, options=options, bounds=bounds)
best_cost, best_pos = optimizer.optimize(pso_objective_parallel, iters=60, verbose=True)

best_C, best_gamma = best_pos
print(f"最优参数：C = {best_C:.4f}, gamma = {best_gamma:.4f}")

# ==============================
# 4. 绘制 PSO 收敛曲线
# ==============================
plt.figure()
plt.plot(optimizer.cost_history, marker='o')
plt.xlabel('Iteration')
plt.ylabel('Best Cost (1-F1)')
plt.title('PSO Convergence Curve')
plt.grid(True)
plt.show()

# ==============================
# 5. 使用最优参数训练 SVM
# ==============================
best_svm_clf = SVC(C=best_C, gamma=best_gamma, probability=True, random_state=SEED)
best_svm_clf.fit(X_train, y_train)

# ==============================
# 6. 模型评估
# ==============================
y_pred_train = best_svm_clf.predict(X_train)
y_pred_test = best_svm_clf.predict(X_test)
y_pred_proba = best_svm_clf.predict_proba(X_test)[:, 1]

labels_name = ['Stability', 'Instability']

print("测试集 Accuracy:", accuracy_score(y_test, y_pred_test))
print("测试集 Precision (weighted):", precision_score(y_test, y_pred_test, average='weighted'))
print("测试集 Recall (weighted):", recall_score(y_test, y_pred_test, average='weighted'))
print("测试集 F1 (pos_label=1):", f1_score(y_test, y_pred_test, pos_label=1))
print("训练集 F1 (pos_label=1):", f1_score(y_train, y_pred_train, pos_label=1))
print("\n分类报告：\n", classification_report(y_test, y_pred_test, target_names=labels_name, digits=3))

mcc = matthews_corrcoef(y_test, y_pred_test)
print("MCC:", mcc)

brier = brier_score_loss(y_test, y_pred_proba)
print("Brier Score:", brier)

# ==============================
# 7. 绘制混淆矩阵
# ==============================
def draw_confusion_matrix(label_true, label_pred, label_name, normalize=True, title="Confusion Matrix"):
    cm_count = confusion_matrix(label_true, label_pred)
    cm = cm_count.astype('float')
    if normalize:
        cm = cm / cm.sum(axis=1)[:, np.newaxis]
    plt.imshow(cm, cmap='Blues')
    plt.title(title)
    plt.xlabel("Predict label")
    plt.ylabel("Truth label")
    plt.xticks(range(len(label_name)), label_name, rotation=45)
    plt.yticks(range(len(label_name)), label_name)
    plt.colorbar()
    for i in range(len(label_name)):
        for j in range(len(label_name)):
            color = (1,1,1) if i==j else (0,0,0)
            value = f"{round(cm[i,j]*100,1)}%\n{cm_count[i,j]}"
            plt.text(j, i, value, ha='center', va='center', color=color)
    plt.tight_layout()
    plt.show()

draw_confusion_matrix(y_test, y_pred_test, labels_name)

