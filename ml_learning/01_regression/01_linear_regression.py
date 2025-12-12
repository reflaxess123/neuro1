# -*- coding: utf-8 -*-
"""
=============================================================================
UROK 1: LINEAR REGRESSION (Lineynaya Regressiya)
=============================================================================

ТЕОРИЯ:
-------
Линейная регрессия — это самый базовый алгоритм машинного обучения.
Он пытается найти линейную зависимость между признаками (X) и целевой
переменной (y).

ФОРМУЛА:
    y = w₀ + w₁x₁ + w₂x₂ + ... + wₙxₙ

где:
    - y — предсказанное значение
    - w₀ — bias (смещение, свободный член)
    - w₁...wₙ — веса (коэффициенты) для каждого признака
    - x₁...xₙ — значения признаков

КАК ЭТО РАБОТАЕТ:
1. Алгоритм получает данные (X, y)
2. Ищет такие веса w, которые минимизируют ошибку предсказания
3. Ошибка измеряется как MSE (Mean Squared Error):
   MSE = (1/n) * Σ(y_true - y_pred)²

МЕТОД ОПТИМИЗАЦИИ:
- Аналитическое решение: w = (XᵀX)⁻¹Xᵀy (метод наименьших квадратов)
- Или градиентный спуск для больших данных

КОГДА ИСПОЛЬЗОВАТЬ:
✓ Линейная зависимость между переменными
✓ Непрерывная целевая переменная (регрессия)
✓ Нужна интерпретируемость (веса показывают важность признаков)
✓ Быстрое обучение и предсказание

КОГДА НЕ ИСПОЛЬЗОВАТЬ:
✗ Нелинейные зависимости
✗ Много выбросов в данных
✗ Мультиколлинеарность (признаки сильно коррелируют)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Установим seed для воспроизводимости
np.random.seed(42)

# =============================================================================
# ЧАСТЬ 1: Простая линейная регрессия (один признак)
# =============================================================================
print("=" * 60)
print("ЧАСТЬ 1: Простая линейная регрессия")
print("=" * 60)

# Генерируем синтетические данные
# y = 3x + 5 + noise
n_samples = 100
X_simple = np.random.uniform(0, 10, n_samples).reshape(-1, 1)  # Признак
noise = np.random.normal(0, 2, n_samples)  # Шум
y_simple = 3 * X_simple.flatten() + 5 + noise  # Целевая переменная

print(f"\nФорма X: {X_simple.shape}")  # (100, 1) — 100 примеров, 1 признак
print(f"Форма y: {y_simple.shape}")    # (100,) — 100 значений

# Разделяем на train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_simple, y_simple, test_size=0.2, random_state=42
)
print(f"\nРазмер обучающей выборки: {len(X_train)}")
print(f"Размер тестовой выборки: {len(X_test)}")

# Создаём и обучаем модель
model = LinearRegression()
model.fit(X_train, y_train)  # Обучение — находим оптимальные веса

# Смотрим найденные параметры
print(f"\n--- Найденные параметры ---")
print(f"Коэффициент (наклон): {model.coef_[0]:.4f}")  # Должен быть ≈ 3
print(f"Свободный член (intercept): {model.intercept_:.4f}")  # Должен быть ≈ 5
print(f"Истинные параметры: наклон=3, intercept=5")

# Делаем предсказания
y_pred = model.predict(X_test)

# Оцениваем качество
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"\n--- Метрики качества ---")
print(f"MSE (среднеквадратичная ошибка): {mse:.4f}")
print(f"RMSE (корень из MSE): {rmse:.4f}")
print(f"R² (коэффициент детерминации): {r2:.4f}")
print(f"  R²=1 — идеальное предсказание")
print(f"  R²=0 — модель не лучше среднего значения")

# Визуализация
plt.figure(figsize=(12, 4))

# График 1: Данные и линия регрессии
plt.subplot(1, 3, 1)
plt.scatter(X_train, y_train, alpha=0.6, label='Train data')
plt.scatter(X_test, y_test, alpha=0.6, label='Test data')
X_line = np.linspace(0, 10, 100).reshape(-1, 1)
plt.plot(X_line, model.predict(X_line), 'r-', linewidth=2, label='Regression line')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Линейная регрессия')
plt.legend()

# График 2: Предсказания vs Реальность
plt.subplot(1, 3, 2)
plt.scatter(y_test, y_pred, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', label='Ideal')
plt.xlabel('Истинные значения')
plt.ylabel('Предсказания')
plt.title(f'Предсказания vs Реальность (R²={r2:.3f})')
plt.legend()

# График 3: Остатки (residuals)
plt.subplot(1, 3, 3)
residuals = y_test - y_pred
plt.scatter(y_pred, residuals, alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Предсказания')
plt.ylabel('Остатки (y_true - y_pred)')
plt.title('Анализ остатков')

plt.tight_layout()
plt.savefig('ml_learning/01_regression/01_linear_regression_simple.png', dpi=150)
plt.show()

# =============================================================================
# ЧАСТЬ 2: Множественная линейная регрессия (несколько признаков)
# =============================================================================
print("\n" + "=" * 60)
print("ЧАСТЬ 2: Множественная линейная регрессия")
print("=" * 60)

# Генерируем данные с несколькими признаками
# y = 2*x₁ + 3*x₂ - 1.5*x₃ + 10 + noise
n_samples = 200
n_features = 3

X_multi = np.random.uniform(-5, 5, (n_samples, n_features))
true_weights = np.array([2, 3, -1.5])
true_bias = 10

y_multi = X_multi @ true_weights + true_bias + np.random.normal(0, 1, n_samples)

print(f"\nФорма X: {X_multi.shape}")  # (200, 3)
print(f"Форма y: {y_multi.shape}")    # (200,)

# Разделяем данные
X_train, X_test, y_train, y_test = train_test_split(
    X_multi, y_multi, test_size=0.2, random_state=42
)

# Обучаем модель
model_multi = LinearRegression()
model_multi.fit(X_train, y_train)

print(f"\n--- Найденные параметры ---")
print(f"Веса: {model_multi.coef_}")
print(f"Истинные веса: {true_weights}")
print(f"\nIntercept: {model_multi.intercept_:.4f}")
print(f"Истинный intercept: {true_bias}")

# Предсказания и метрики
y_pred_multi = model_multi.predict(X_test)
print(f"\n--- Метрики ---")
print(f"MSE: {mean_squared_error(y_test, y_pred_multi):.4f}")
print(f"R²: {r2_score(y_test, y_pred_multi):.4f}")

# Важность признаков (по абсолютному значению весов)
feature_importance = np.abs(model_multi.coef_)
print(f"\n--- Важность признаков ---")
for i, (weight, importance) in enumerate(zip(model_multi.coef_, feature_importance)):
    print(f"Признак {i+1}: вес={weight:.4f}, важность={importance:.4f}")

# =============================================================================
# ЧАСТЬ 3: Реализация линейной регрессии вручную
# =============================================================================
print("\n" + "=" * 60)
print("ЧАСТЬ 3: Линейная регрессия вручную (градиентный спуск)")
print("=" * 60)


class LinearRegressionManual:
    """
    Линейная регрессия, реализованная с нуля.
    Использует градиентный спуск для оптимизации.
    """

    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.loss_history = []

    def fit(self, X, y):
        n_samples, n_features = X.shape

        # Инициализируем веса нулями
        self.weights = np.zeros(n_features)
        self.bias = 0

        # Градиентный спуск
        for i in range(self.n_iterations):
            # Предсказание: y_pred = X @ w + b
            y_pred = X @ self.weights + self.bias

            # Вычисляем ошибку (loss)
            loss = np.mean((y - y_pred) ** 2)
            self.loss_history.append(loss)

            # Вычисляем градиенты
            # dL/dw = -2/n * Σ(y - y_pred) * X
            # dL/db = -2/n * Σ(y - y_pred)
            dw = (-2 / n_samples) * (X.T @ (y - y_pred))
            db = (-2 / n_samples) * np.sum(y - y_pred)

            # Обновляем веса
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            if i % 200 == 0:
                print(f"Итерация {i}: Loss = {loss:.4f}")

        return self

    def predict(self, X):
        return X @ self.weights + self.bias


# Тестируем нашу реализацию
print("\nОбучение модели вручную...")
model_manual = LinearRegressionManual(learning_rate=0.01, n_iterations=1000)
model_manual.fit(X_train, y_train)

print(f"\n--- Сравнение sklearn vs ручная реализация ---")
print(f"sklearn веса: {model_multi.coef_}")
print(f"Ручные веса:  {model_manual.weights}")
print(f"\nsklearn bias: {model_multi.intercept_:.4f}")
print(f"Ручной bias:  {model_manual.bias:.4f}")

# График сходимости
plt.figure(figsize=(8, 4))
plt.plot(model_manual.loss_history)
plt.xlabel('Итерация')
plt.ylabel('MSE Loss')
plt.title('Сходимость градиентного спуска')
plt.grid(True)
plt.savefig('ml_learning/01_regression/01_gradient_descent_convergence.png', dpi=150)
plt.show()

# =============================================================================
# ЧАСТЬ 4: Практические советы
# =============================================================================
print("\n" + "=" * 60)
print("ПРАКТИЧЕСКИЕ СОВЕТЫ")
print("=" * 60)

print("""
1. НОРМАЛИЗАЦИЯ ДАННЫХ
   - Линейная регрессия чувствительна к масштабу признаков
   - Используйте StandardScaler или MinMaxScaler

2. ПРОВЕРКА ДОПУЩЕНИЙ
   - Линейная зависимость (постройте scatter plots)
   - Нормальность остатков
   - Гомоскедастичность (постоянная дисперсия остатков)

3. ПРИЗНАКИ ПЕРЕОБУЧЕНИЯ
   - Большая разница между train и test метриками
   - Очень большие веса

4. ИНТЕРПРЕТАЦИЯ ВЕСОВ
   - Знак: положительный = увеличение признака увеличивает y
   - Величина: больше вес = сильнее влияние (только для нормализованных данных!)

5. КОГДА ИСПОЛЬЗОВАТЬ
   - Baseline модель для любой задачи регрессии
   - Когда нужна интерпретируемость
   - Когда данных мало
""")

print("\nГотово! Переходим к следующему уроку: Ridge/Lasso регрессия")
