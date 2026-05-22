"""
Support Vector Machine - Soft Margin
------------------------------------
Prueba los 5 casos de la base de datos usando SVM con Soft Margin.
Basado en el código original entregado por el profesor.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix


# ============================================================
# Clase Linear SVM - versión Soft Margin
# ============================================================

class LinearSVM:
    def __init__(self, learning_rate=1e-3, lambda_param=1e-2, n_iters=1000):
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def _get_cls_map(self, y):
        return np.where(y <= 0, -1, 1)

    def _compute_slack(self, x, idx):
        linear_model = np.dot(x, self.w) + self.b
        xi = max(0, 1 - self.y[idx] * linear_model)
        return xi

    def _get_gradients(self, xi, x, idx):
        if xi == 0:
            dw = self.lambda_param * self.w
            db = 0
        else:
            dw = self.lambda_param * self.w - np.dot(self.y[idx], x)
            db = -self.y[idx]

        return dw, db

    def _update_weights_bias(self, dw, db):
        self.w -= self.lr * dw
        self.b -= self.lr * db

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0
        self.y = self._get_cls_map(y)

        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                xi = self._compute_slack(x_i, idx)
                dw, db = self._get_gradients(xi, x_i, idx)
                self._update_weights_bias(dw, db)

    def get_support_vectors(self, X, y):
        support_vector_idx = np.where(
            np.abs(y * (np.dot(X, self.w) + self.b) - 1) <= 0.05
        )[0]
        return support_vector_idx

    def get_slack_variables(self, X, y):
        y_mapped = self._get_cls_map(y)
        slacks = np.zeros(len(X))

        for i, x_i in enumerate(X):
            slacks[i] = max(
                0,
                1 - y_mapped[i] * (np.dot(x_i, self.w) + self.b)
            )

        return slacks

    def predict(self, X):
        estimate = np.dot(X, self.w) + self.b
        prediction = np.sign(estimate)

        # Si justo cae en 0, lo mandamos a clase 1 para evitar etiqueta 0.
        prediction[prediction == 0] = 1

        return prediction


# ============================================================
# Funciones de gráficos
# ============================================================

def plot_svm(X_train, y_train, X_test, y_test, model, title="SVM"):
    support_vector_idx = model.get_support_vectors(X_train, y_train)
    slacks = model.get_slack_variables(X_train, y_train)
    w, b = model.w, model.b

    plt.figure(num=title, figsize=(9, 6))

    plt.scatter(
        X_train[:, 0],
        X_train[:, 1],
        c=["red" if yi == 1 else "yellow" for yi in y_train],
        s=50,
        zorder=3,
        label="Train"
    )

    plt.scatter(
        X_test[:, 0],
        X_test[:, 1],
        c=["darkred" if yi == 1 else "orange" for yi in y_test],
        s=70,
        marker="*",
        zorder=3,
        label="Test"
    )

    sv_colors = ["red" if y_train[i] == 1 else "yellow" for i in support_vector_idx]

    plt.scatter(
        X_train[support_vector_idx][:, 0],
        X_train[support_vector_idx][:, 1],
        s=150,
        linewidth=1.5,
        facecolors="none",
        edgecolors=sv_colors,
        label="Support Vectors",
        zorder=4
    )

    ax = plt.gca()
    xlim = ax.get_xlim()
    xx = np.linspace(*xlim)

    if abs(w[1]) < 1e-8:
        plt.title(title + " | No se pudo graficar frontera: w[1]≈0")
        plt.xlabel("Feature 1")
        plt.ylabel("Feature 2")
        plt.grid(True)
        plt.legend()
        return

    yy = -(w[0] * xx + b) / w[1]

    norm_w = np.linalg.norm(w)
    if norm_w == 0:
        plt.title(title + " | No se pudo graficar margen: ||w||=0")
        plt.xlabel("Feature 1")
        plt.ylabel("Feature 2")
        plt.grid(True)
        plt.legend()
        return

    margin = 1 / norm_w
    offset = np.sqrt(1 + (w[0] / w[1]) ** 2) * margin

    yy_down = yy - offset
    yy_up = yy + offset

    plt.plot(
        xx,
        yy,
        color="black",
        linestyle="-",
        linewidth=2,
        label="Decision boundary"
    )

    plt.plot(
        xx,
        yy_down,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label="Margin -1"
    )

    plt.plot(
        xx,
        yy_up,
        color="blue",
        linestyle="--",
        linewidth=1.5,
        label="Margin +1"
    )

    # Dibujar segmentos de slack para puntos que violan el margen
    for i, (x_i, xi) in enumerate(zip(X_train, slacks)):
        if xi > 0:
            margin_boundary_y = -(w[0] * x_i[0] + b) / w[1]

            if y_train[i] == 1:
                margin_boundary_y += offset
            else:
                margin_boundary_y -= offset

            plt.plot(
                [x_i[0], x_i[0]],
                [x_i[1], margin_boundary_y],
                color="gray",
                linewidth=1.2,
                linestyle=":",
                alpha=0.8
            )

            plt.text(
                x_i[0] + 0.08,
                (x_i[1] + margin_boundary_y) / 2,
                f"ξ={xi:.2f}",
                fontsize=7,
                color="dimgray"
            )

    total_slack = slacks.sum()

    plt.title(f"{title} | ∑ξᵢ={total_slack:.3f} | λ={model.lambda_param}")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()


def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred, labels=[-1, 1])

    plt.figure(num=title, figsize=(5, 5))
    plt.imshow(cm, cmap="Blues")

    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    classes = [-1, 1]
    plt.xticks([0, 1], classes)
    plt.yticks([0, 1], classes)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=14
            )

    plt.colorbar()
    plt.tight_layout()


# ============================================================
# Base de datos: 5 casos
# ============================================================

def get_cases():
    cases = {}

    cases["Caso 01"] = {
        "X": np.array([
            [2.9, 3.4],
            [3.5, 1.1],
            [4.4, -0.2],
            [2.6, -1.9],
            [3.8, 0.5],
            [0.6, 2.0],
            [0.2, -1.2],
            [0.9, 0.8],
            [-0.5, 1.1],
            [-1.0, -0.4],
            [-3.2, 2.2],
            [-2.8, 0.4],
            [-4.3, -1.4],
            [-3.5, -2.0],
            [-2.6, -0.9],
            [-0.3, 2.4],
            [-0.8, -0.5],
            [-0.6, 1.2],
            [0.7, -1.1],
            [1.3, 0.7]
        ]),
        "y": np.array([1] * 10 + [-1] * 10)
    }

    cases["Caso 02"] = {
        "X": np.array([
            [3.0, 2.8],
            [2.5, 1.2],
            [4.3, 0.3],
            [3.8, -1.8],
            [2.7, -2.4],
            [0.6, 1.0],
            [0.9, -0.9],
            [0.4, 2.2],
            [-0.7, 0.8],
            [-1.5, -0.6],
            [-3.3, 2.6],
            [-2.5, 1.1],
            [-4.2, -1.5],
            [-3.8, -2.1],
            [-2.6, -0.7],
            [-0.3, 1.7],
            [-0.7, -2.0],
            [-0.2, 0.9],
            [0.9, -1.2],
            [1.4, 0.5]
        ]),
        "y": np.array([1] * 10 + [-1] * 10)
    }

    cases["Caso 03"] = {
        "X": np.array([
            [3.1, 2.4],
            [4.2, -0.3],
            [2.6, -2.5],
            [3.8, 1.0],
            [0.3, 2.1],
            [0.8, -0.7],
            [0.5, 1.6],
            [0.6, -2.0],
            [-0.4, 0.9],
            [-0.7, -1.3],
            [-3.0, 1.8],
            [-4.1, -0.6],
            [-2.7, -2.2],
            [-3.5, 0.3],
            [-0.4, 1.5],
            [-0.6, -0.5],
            [-0.3, -1.8],
            [-0.9, 2.3],
            [0.5, 0.4],
            [0.3, -1.6]
        ]),
        "y": np.array([
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
        ])
    }

    cases["Caso 04"] = {
        "X": np.array([
            [1.6, 2.5],
            [4.9, 0.8],
            [3.1, 3.2],
            [0.7, 4.2],
            [4.6, -3.8],
            [2.6, 4.6],
            [4.5, -2.8],
            [2.1, 2.8],
            [3.0, 0.2],
            [1.2, 3.5],
            [0.9, -1.1],
            [-1.1, 2.2],
            [0.1, 0.0],
            [1.0, -1.4],
            [2.2, -2.1],
            [-1.8, 3.1],
            [-2.6, -0.1],
            [-3.3, 1.0],
            [-3.7, -0.9],
            [0.1, -0.4],
            [-5.0, -1.2],
            [-2.2, -4.5],
            [-4.2, -2.9],
            [-1.0, -3.8],
            [-3.7, 0.2],
            [-4.0, 2.0],
            [0.1, -4.7],
            [-4.0, 2.9],
            [0.1, -3.5],
            [-1.7, -3.5],
            [0.5, -1.0],
            [1.6, -3.8],
            [-0.9, 0.2],
            [0.8, -2.7],
            [0.9, -3.0],
            [-1.4, 1.3],
            [1.7, -0.3],
            [3.5, -2.7],
            [1.8, -1.0],
            [1.8, 2.4]
        ]),
        "y": np.array([
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
        ])
    }

    cases["Caso 05"] = {
        "X": np.array([
            [0.0, 3.6],
            [2.6, 4.7],
            [-0.9, 2.1],
            [-2.3, 3.5],
            [4.1, 2.6],
            [3.0, 2.3],
            [1.1, 1.5],
            [3.1, 1.0],
            [4.0, -0.1],
            [3.3, 3.6],
            [-2.0, 1.6],
            [-4.3, 3.7],
            [4.0, -3.1],
            [3.6, -3.2],
            [-2.0, 1.8],
            [0.2, 0.1],
            [-4.5, -2.1],
            [2.2, -4.8],
            [-2.9, -4.5],
            [-1.9, 0.8],
            [-3.7, -3.2],
            [0.2, -3.3],
            [-2.0, -2.2],
            [0.4, -2.8],
            [-3.6, -1.0],
            [-3.3, -3.2],
            [-1.2, -4.6],
            [-1.3, -1.2],
            [2.8, -4.6],
            [-4.5, -4.3],
            [-2.7, 0.9],
            [1.7, -2.6],
            [4.2, -4.3],
            [2.4, -2.7],
            [-4.4, 2.8],
            [1.7, -2.2],
            [2.6, -1.2],
            [3.5, -2.3],
            [2.9, 3.9],
            [2.0, -0.5]
        ]),
        "y": np.array([
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
        ])
    }

    return cases


# ============================================================
# Experimento por caso
# ============================================================

def run_case(case_name, X, y, lambdas):
    print("\n" + "=" * 70)
    print(f"{case_name} - SVM CON SOFT MARGIN")
    print("=" * 70)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"Total de datos: {len(X)}")
    print(f"Datos de entrenamiento: {len(X_train)}")
    print(f"Datos de prueba: {len(X_test)}")

    for lam in lambdas:
        model_svm = LinearSVM(lambda_param=lam)
        model_svm.fit(X_train, y_train)

        y_pred = model_svm.predict(X_test)
        accuracy = np.mean(y_pred == y_test)
        cm = confusion_matrix(y_test, y_pred, labels=[-1, 1])

        slacks = model_svm.get_slack_variables(X_train, y_train)
        total_slack = slacks.sum()
        n_violated = np.sum(slacks > 0)

        print("\n------------------------------------------------------------")
        print(f"Lambda = {lam}")
        print(f"Accuracy = {accuracy:.4f}")
        print(f"Suma de slacks ∑ξᵢ = {total_slack:.4f}")
        print(f"Puntos con ξᵢ > 0 = {n_violated}")
        print("Matriz de confusión")
        print("Filas: real [-1, 1] | Columnas: predicho [-1, 1]")
        print(cm)

        plot_confusion_matrix(
            y_test,
            y_pred,
            title=f"{case_name} - Soft Margin SVM - lambda={lam}"
        )

        plot_svm(
            X_train,
            y_train,
            X_test,
            y_test,
            model_svm,
            title=f"{case_name} - Soft Margin SVM - lambda={lam}"
        )


def main():
    print("\n\nSoft Margin SVM with Slack Variables ξᵢ\n\n")

    cases = get_cases()
    lambdas = [10, 1, 0.1, 1e-2, 1e-5]

    for case_name, data in cases.items():
        run_case(
            case_name=case_name,
            X=data["X"],
            y=data["y"],
            lambdas=lambdas
        )

    plt.show()


if __name__ == "__main__":
    main()