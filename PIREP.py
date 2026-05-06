import geopandas as gpd
import pandas as pd
import os

# ===================== 只需要改这里！=====================
PIREP_SHP_DIR = r"D:\pcProject\CATprediction\Data\PIREP_7"  # 你的SHP文件所在文件夹
OUTPUT_DIR = r"D:\pcProject\CATprediction\Data\PIREP_7_Parse"  # 输出文件夹
# =========================================================

# 创建输出文件夹
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 找到所有shp文件
shp_files = [f for f in os.listdir(PIREP_SHP_DIR) if f.endswith('.shp')]
print(f"✅ 找到 {len(shp_files)} 个SHP文件：{shp_files}")

# 遍历解析每个文件（无筛选、无报错版）
for file in shp_files:
    path = os.path.join(PIREP_SHP_DIR, file)
    print(f"\n{'=' * 50}")
    print(f"正在解析：{file}")
    print(f"{'=' * 50}")

    # 1. 读取SHP（自动关联DBF/SHX/PRJ，完全安全）
    gdf = gpd.read_file(path)

    # 2. 打印【你所有的真实字段名】（最重要！）
    print(f"\n📋 你的数据包含的所有列名：")
    for idx, col in enumerate(gdf.columns):
        print(f"  {idx + 1}. {col}")

    # 3. 打印前5行数据（看内容）
    print(f"\n📊 数据前5行预览：")
    print(gdf.head())

    # 4. 导出完整CSV（用Excel打开，一目了然）
    csv_name = os.path.splitext(file)[0] + "_all.csv"
    csv_path = os.path.join(OUTPUT_DIR, csv_name)
    gdf.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n💾 完整数据已导出：{csv_path}")

print(f"\n🎉 解析完成！请打开CSV文件查看所有数据")