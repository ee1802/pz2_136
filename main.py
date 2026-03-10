import numpy as np
import logging

# Настройка логгера
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def solve_decision_matrix():
    logger.info("Старт процесса принятия решения...")

    # 1. Исходная матрица затрат (строки - стратегии A, столбцы - состояния природы П)
    # Данные восстановлены на основе расчетов из презентации
    A = np.array([
        [6, 12, 20, 24],  # A1
        [11, 7, 15, 28],  # A2
        [17, 15, 9, 23],  # A3
        [21, 18, 15, 15]  # A4
    ])

    strategies = ['A1', 'A2', 'A3', 'A4']
    logger.info(f"Матрица затрат инициализирована:\n{A}")

    # --- КРИТЕРИЙ ВАЛЬДА (Минимакс для затрат) ---
    # Выбираем стратегию, где максимальные потери минимальны
    max_per_strategy = np.max(A, axis=1)
    wald_idx = np.argmin(max_per_strategy)
    wald_strategy = strategies[wald_idx]
    logger.info(f"Критерий Вальда: максимумы строк {max_per_strategy}, выбран {wald_strategy}")

    # --- МАТРИЦА РИСКОВ (Сэвиджа) ---
    # r_ij = a_ij - min(a_j) для каждого столбца
    min_per_column = np.min(A, axis=0)
    R = A - min_per_column
    logger.info(f"Матрица рисков построена:\n{R}")

    # --- КРИТЕРИЙ СЭВИДЖА ---
    # Минимизируем максимальный риск
    max_risk_per_strategy = np.max(R, axis=1)
    savage_idx = np.argmin(max_risk_per_strategy)
    savage_strategy = strategies[savage_idx]
    logger.info(f"Критерий Сэвиджа: макс. риски {max_risk_per_strategy}, выбран {savage_strategy}")

    # --- КРИТЕРИЙ ГУРВИЦА ---
    # Используем коэффициент оптимизма p = 0.5 (как в примере презентации)
    p = 0.5
    min_vals = np.min(A, axis=1)
    max_vals = np.max(A, axis=1)
    hurwitz_values = p * min_vals + (1 - p) * max_vals
    hurwitz_idx = np.argmin(hurwitz_values)
    hurwitz_strategy = strategies[hurwitz_idx]
    logger.info(f"Критерий Гурвица (p=0.5): значения {hurwitz_values}, выбран {hurwitz_strategy}")

    # --- ФОРМИРОВАНИЕ ОТЧЕТА ---
    print("\n" + "=" * 50)
    print(" ОТЧЕТ ПО ПРИНЯТИЮ РЕШЕНИЙ (МАТРИЦА ЗАТРАТ)")
    print("=" * 50)
    print(f"Матрица затрат:\n{A}")
    print("-" * 30)
    print(f"1. Критерий Вальда (Минимакс):")
    for i, s in enumerate(strategies):
        print(f"   - {s}: max = {max_per_strategy[i]}")
    print(f"   => Оптимальная стратегия: {wald_strategy}")

    print(f"\n2. Критерий Сэвиджа (Мин. риск):")
    print(f"   Матрица рисков R:\n{R}")
    for i, s in enumerate(strategies):
        print(f"   - {s}: max risk = {max_risk_per_strategy[i]}")
    print(f"   => Оптимальная стратегия: {savage_strategy}")

    print(f"\n3. Критерий Гурвица (p = {p}):")
    for i, s in enumerate(strategies):
        print(f"   - {s}: {p}*{min_vals[i]} + (1-{p})*{max_vals[i]} = {hurwitz_values[i]}")
    print(f"   => Оптимальная стратегия: {hurwitz_strategy}")
    print("=" * 50)


if __name__ == "__main__":
    solve_decision_matrix()