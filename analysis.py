import pandas as pd
import numpy as np
from scipy import stats

# ============================================
# ШАГ 1 — Загрузка и очистка данных
# ============================================

control = pd.read_csv('control_group.csv', sep=';')
test = pd.read_csv('test_group.csv', sep=';')

df = pd.concat([control, test], ignore_index=True)
df = df.dropna()

print(f"Строк после очистки: {len(df)}")
print(df['Campaign Name'].value_counts())

# ============================================
# ШАГ 2 — Разбивка на группы
# ============================================

control = df[df['Campaign Name'] == 'Control Campaign']
test = df[df['Campaign Name'] == 'Test Campaign']

print(f"\nControl: {len(control)} дней")
print(f"Test: {len(test)} дней")

# ============================================
# ШАГ 3 — Исследование данных
# ============================================

print("\n=== Control ===")
print(f"Среднее покупок в день: {control['# of Purchase'].mean():.1f}")
print(f"Медиана:                {control['# of Purchase'].median():.1f}")
print(f"Std:                    {control['# of Purchase'].std():.1f}")

print("\n=== Test ===")
print(f"Среднее покупок в день: {test['# of Purchase'].mean():.1f}")
print(f"Медиана:                {test['# of Purchase'].median():.1f}")
print(f"Std:                    {test['# of Purchase'].std():.1f}")

# ============================================
# ШАГ 4 — Гипотеза
# H₀: среднее количество покупок одинаково в обеих группах
# H₁: новая кампания даёт больше покупок в день
# Метрика: # of Purchase
# Порог: 0.05
# ============================================

# ============================================
# ШАГ 5 — T-тест
# ============================================

t_stat, p_value = stats.ttest_ind(
    control['# of Purchase'],
    test['# of Purchase']
)

print(f"\nT-статистика: {t_stat:.3f}")
print(f"P-value:      {p_value:.3f}")
print("Результат: значимо!" if p_value < 0.05 else "Результат: незначимо")

# ============================================
# ШАГ 6 — Практическая значимость
# ============================================

mean_control = control['# of Purchase'].mean()
mean_test = test['# of Purchase'].mean()

lift_abs = mean_test - mean_control
lift_rel = (mean_test - mean_control) / mean_control * 100

print(f"\nАбсолютный прирост: {lift_abs:.1f} покупок в день")
print(f"Относительный прирост: {lift_rel:.1f}%")

# ============================================
# ШАГ 7 — Bootstrap и доверительный интервал
# ============================================

n_bootstrap = 10000
diff_means = []

for _ in range(n_bootstrap):
    sample_control = control['# of Purchase'].sample(n=len(control), replace=True).mean()
    sample_test = test['# of Purchase'].sample(n=len(test), replace=True).mean()
    diff_means.append(sample_test - sample_control)

diff_means = np.array(diff_means)

ci_lower = np.percentile(diff_means, 2.5)
ci_upper = np.percentile(diff_means, 97.5)

print(f"95% ДИ: [{ci_lower:.1f}, {ci_upper:.1f}] покупок")

# ============================================
# ШАГ 8 — Финальный вывод
# ============================================

print("\n================================================")
print("ИТОГОВЫЙ ВЫВОД")
print("================================================")
print(f"Control:  {mean_control:.1f} покупок/день")
print(f"Test:     {mean_test:.1f} покупок/день")
print(f"Разница:  {lift_abs:.1f} покупок ({lift_rel:.1f}%)")
print(f"P-value:  {p_value:.3f}")
print(f"95% ДИ:   [{ci_lower:.1f}, {ci_upper:.1f}]")
print("------------------------------------------------")
if p_value < 0.05:
    print("РЕКОМЕНДАЦИЯ: запустить новую кампанию")
else:
    print("РЕКОМЕНДАЦИЯ: не переключаться на новую кампанию")
print("================================================")


# ============================================
# АНАЛИЗ ВТОРОЙ МЕТРИКИ — Website Clicks
# ============================================

print("\n=== Website Clicks — Control ===")
print(f"Среднее кликов в день: {control['# of Website Clicks'].mean():.1f}")
print(f"Медиана:               {control['# of Website Clicks'].median():.1f}")
print(f"Std:                   {control['# of Website Clicks'].std():.1f}")

print("\n=== Website Clicks — Test ===")
print(f"Среднее кликов в день: {test['# of Website Clicks'].mean():.1f}")
print(f"Медиана:               {test['# of Website Clicks'].median():.1f}")
print(f"Std:                   {test['# of Website Clicks'].std():.1f}")

# T-тест
t_stat2, p_value2 = stats.ttest_ind(
    control['# of Website Clicks'],
    test['# of Website Clicks']
)

print(f"\nT-статистика: {t_stat2:.3f}")
print(f"P-value:      {p_value2:.3f}")
print("Результат: значимо!" if p_value2 < 0.05 else "Результат: незначимо")

# Практическая значимость
mean_control_clicks = control['# of Website Clicks'].mean()
mean_test_clicks = test['# of Website Clicks'].mean()

lift_abs2 = mean_test_clicks - mean_control_clicks
lift_rel2 = (mean_test_clicks - mean_control_clicks) / mean_control_clicks * 100

print(f"\nАбсолютный прирост: {lift_abs2:.1f} кликов в день")
print(f"Относительный прирост: {lift_rel2:.1f}%")

# Bootstrap
diff_means2 = []

for _ in range(n_bootstrap):
    sample_control2 = control['# of Website Clicks'].sample(n=len(control), replace=True).mean()
    sample_test2 = test['# of Website Clicks'].sample(n=len(test), replace=True).mean()
    diff_means2.append(sample_test2 - sample_control2)

diff_means2 = np.array(diff_means2)

ci_lower2 = np.percentile(diff_means2, 2.5)
ci_upper2 = np.percentile(diff_means2, 97.5)

print(f"95% ДИ: [{ci_lower2:.1f}, {ci_upper2:.1f}] кликов")

# Итог
print("\n================================================")
print("ИТОГОВЫЙ ВЫВОД — Website Clicks")
print("================================================")
print(f"Control:  {mean_control_clicks:.1f} кликов/день")
print(f"Test:     {mean_test_clicks:.1f} кликов/день")
print(f"Разница:  {lift_abs2:.1f} кликов ({lift_rel2:.1f}%)")
print(f"P-value:  {p_value2:.3f}")
print(f"95% ДИ:   [{ci_lower2:.1f}, {ci_upper2:.1f}]")
print("------------------------------------------------")
if p_value2 < 0.05:
    print("РЕКОМЕНДАЦИЯ: новая кампания даёт больше кликов")
else:
    print("РЕКОМЕНДАЦИЯ: разницы в кликах нет")
print("================================================")