import pandas as pd
import matplotlib.pyplot as plt
import os

# 文件路径
base = "data/CSVs"
files = ["train.csv", "val.csv", "test.csv"]

counts = {}

# 统计每个文件的行数
for f in files:
    df = pd.read_csv(os.path.join(base, f))
    counts[f.replace(".csv", "")] = len(df)

# 打印结果
print("✅ CSV 文件行数统计：")
for name, n in counts.items():
    print(f"{name}: {n} 行")

# 画条形图
plt.bar(counts.keys(), counts.values())
plt.title("Number of Samples in Each CSV File")
plt.ylabel("Number of Images")
plt.xlabel("Dataset Split")

# 添加数字标签
for i, v in enumerate(counts.values()):
    plt.text(i, v + 1, str(v), ha='center')

# 保存图像
plt.savefig(os.path.join(base, "csv_counts_bar_chart.png"))
plt.show()
