
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

file_path = 'C:\\Code\\SRM\\Tasks\\Coding Ninjas\\quen\\student_wellbeing_dataset.csv'
df = pd.read_csv(file_path)

print(f"\n DUPLICATE ROWS :\n{df.duplicated().sum()} duplicate(s) found.")

df = df.drop_duplicates().reset_index(drop=True)

numeric_cols = ['Hours_Study', 'Sleep_Hours', 'Screen_Time', 'Attendance', 'CGPA']
categorical_cols = ['Extracurricular', 'Stress_Level']

for col in numeric_cols:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())

 

df['Extracurricular'] = df['Extracurricular'].astype(str).str.strip().str.capitalize()
df['Stress_Level'] = df['Stress_Level'].astype(str).str.strip().str.capitalize()

df.loc[~df['Extracurricular'].isin(['Yes', 'No']), 'Extracurricular'] = 'Unknown'
df.loc[~df['Stress_Level'].isin(['Low', 'Medium', 'High']), 'Stress_Level'] = 'Unknown'

df = df[(df['CGPA'] >= 0) & (df['CGPA'] <= 10)]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df[
    (df['Hours_Study'] >= 0) &
    (df['Sleep_Hours'] >= 0) &
    (df['Screen_Time'] >= 0) &
    (df['Attendance'] >= 0) & (df['Attendance'] <= 100)
].dropna(subset=numeric_cols).reset_index(drop=True)

print(f"\n✅ Cleaned dataset shape: {df.shape}")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Well-being Factors vs CGPA', fontsize=16)

axes[0, 0].scatter(df['Hours_Study'], df['CGPA'], alpha=0.6, color='blue')
axes[0, 0].set_xlabel('Hours of Study per Day')
axes[0, 0].set_ylabel('CGPA')
axes[0, 0].set_title('Study Hours vs CGPA')

axes[0, 1].scatter(df['Sleep_Hours'], df['CGPA'], alpha=0.6, color='green')
axes[0, 1].set_xlabel('Average Sleep Hours')
axes[0, 1].set_ylabel('CGPA')
axes[0, 1].set_title('Sleep Hours vs CGPA')

axes[1, 0].scatter(df['Screen_Time'], df['CGPA'], alpha=0.6, color='red')
axes[1, 0].set_xlabel('Daily Screen Time (hours)')
axes[1, 0].set_ylabel('CGPA')
axes[1, 0].set_title('Screen Time vs CGPA')

axes[1, 1].scatter(df['Attendance'], df['CGPA'], alpha=0.6, color='purple')
axes[1, 1].set_xlabel('Attendance Percentage')
axes[1, 1].set_ylabel('CGPA')
axes[1, 1].set_title('Attendance vs CGPA')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('wellbeing_vs_cgpa.png', dpi=150)
plt.show()

plt.figure(figsize=(8, 5))
stress_order = ['Low', 'Medium', 'High']
valid_stress_df = df[df['Stress_Level'].isin(stress_order)]
stress_cgpa = valid_stress_df.groupby('Stress_Level')['CGPA'].mean().reindex(stress_order)
plt.bar(stress_cgpa.index, stress_cgpa.values, color=['green', 'orange', 'red'])
plt.title('Average CGPA by Stress Level')
plt.ylabel('Average CGPA')
plt.ylim(0, 10)
for i, v in enumerate(stress_cgpa.values):
    plt.text(i, v + 0.1, f"{v:.2f}", ha='center')
plt.savefig('cgpa_by_stress.png', dpi=150)
plt.show()

plt.figure(figsize=(6, 5))
extra_cgpa = df[df['Extracurricular'].isin(['Yes', 'No'])].groupby('Extracurricular')['CGPA'].mean()
plt.bar(extra_cgpa.index, extra_cgpa.values, color=['skyblue', 'lightcoral'])
plt.title('Average CGPA: Extracurricular Activities')
plt.ylabel('Average CGPA')
plt.ylim(0, 10)
for i, v in enumerate(extra_cgpa.values):
    plt.text(i, v + 0.1, f"{v:.2f}", ha='center')
plt.savefig('cgpa_by_extracurricular.png', dpi=150)
plt.show

print("\n" + "="*60)
print("           KEY INSIGHTS")
print("="*60)

corr = df[numeric_cols].corr()['CGPA'].sort_values(ascending=False)
print("\n1. CORRELATION WITH CGPA:")
for col, r in corr.items():
    if col != 'CGPA':
        print(f"   • {col}: {r:.3f}")

stress_stats = valid_stress_df.groupby('Stress_Level')['CGPA'].agg(['mean', 'count'])
print("\n2. STRESS LEVEL IMPACT:")
for level in stress_order:
    if level in stress_stats.index:
        print(f"   • {level}: Avg CGPA = {stress_stats.loc[level, 'mean']:.2f} (n={int(stress_stats.loc[level, 'count'])})")

extra_stats = df[df['Extracurricular'].isin(['Yes', 'No'])].groupby('Extracurricular')['CGPA'].agg(['mean', 'count'])
print("\n3. EXTRACURRICULAR ACTIVITIES:")
for group in ['Yes', 'No']:
    if group in extra_stats.index:
        print(f"   • {group}: Avg CGPA = {extra_stats.loc[group, 'mean']:.2f} (n={int(extra_stats.loc[group, 'count'])})")

sleep_groups = pd.cut(df['Sleep_Hours'], bins=[0, 5, 7, 9, 24], labels=['<5h', '5-7h', '7-9h', '9+h'])
df_sleep = df.copy()
df_sleep['Sleep_Group'] = sleep_groups
sleep_cgpa = df_sleep.groupby('Sleep_Group')['CGPA'].mean().dropna()
best_group = sleep_cgpa.idxmax()
print(f"\n4. HIGHEST CGPA IN '{best_group}' SLEEP GROUP (Avg CGPA: {sleep_cgpa.max():.2f})")

high_att = df[df['Attendance'] >= 85]['CGPA'].mean()
low_att = df[df['Attendance'] < 85]['CGPA'].mean()
print(f"\n5. ATTENDANCE IMPACT:")
print(f"   • ≥85%: Avg CGPA = {high_att:.2f}")
print(f"   • <85%: Avg CGPA = {low_att:.2f}")
print(f"   • Difference: {high_att - low_att:.2f} CGPA points")


df.to_csv('student_wellbeing_cleaned.csv', index=False)
print(f"\n✅ Cleaned dataset saved as 'student_wellbeing_cleaned.csv'")