import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/student_performance.csv")

print(df.head())
print(df.tail())
print(df.info())
print(df.shape)

print("\nmissing value:")
print(df.isnull().sum())

print("\nduplicate records:")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("\ndataset after cleaning:", df.shape[0])

print("\nstatistical summary:")
print(df.describe())

avg_score = df["exam_score"].mean()
print("\navg_score mean:", avg_score)

highest_score =df["exam_score"].max()
print("\nhighest_score:",highest_score)

lowest_score = df["exam_score"].min()
print("\nlowest_score:", lowest_score)

avg_study_hours = df["study_hours"].mean()
print("\navg_study_hours:", avg_study_hours)

gender_analysis = df.groupby("gender")["exam_score"].mean()
print("\nGender-wise Exam Score Analysis:")
print(gender_analysis)

correlation = df["study_hours"].corr(df["exam_score"])
print("\nStudy Hours and Exam Score Correlation:", correlation)

attendance_corr = df["attendance"].corr(df["exam_score"])

print("\nAttendance and Exam Score Correlation:")
print(attendance_corr)

previous_corr = df["previous_score"].corr(df["exam_score"])

print("\nPrevious Score and Exam Score Correlation:")
print(previous_corr)

plt.figure(figsize=(8,5))

sns.scatterplot(
    data = df,
    x=("study_hours"),
    y=("exam_score")
)


plt.title("study hours vs exam score")
plt.xlabel("study hours")
plt.ylabel("exam score")
plt.tight_layout()
plt.savefig("charts/study_hours_vsexam_score.png")
plt.show()

plt.figure(figsize=(8,5))

sns.histplot(
    data = df,
    x=("exam_score"),
    bins=8,
    kde=True
)

plt.title("distribution of exam score")
plt.xlabel("exam score")
plt.ylabel("number of students")

plt.tight_layout()
plt.savefig("charts/distribution_of_exam_score.png")
plt.show()

plt.figure(figsize=(8,5))

sns.barplot(
    data = df,
    x="gender",
    y="exam_score",
    errorbar=None

)

plt.title("gender vs exam score")
plt.xlabel("gender")
plt.ylabel("exam score")
plt.tight_layout()
plt.savefig("charts/gender vs exam score.png")
plt.show()

print("\n========== DATA ANALYSIS INSIGHTS ==========")


print("1. Students who study more generally score higher.")


print("2. Average exam score:", df["exam_score"].mean())


print("3. Highest exam score:", df["exam_score"].max())


print("4. Lowest exam score:", df["exam_score"].min())


print("5. Average score by gender:")
print(df.groupby("gender")["exam_score"].mean())


print("6. Correlation between study hours and exam score:")
print(df["study_hours"].corr(df["exam_score"]))