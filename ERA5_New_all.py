import xarray as xr
import pandas as pd
import os

# ======================
# 文件夹路径
# ======================
input_dir = r"D:\pcProject\CATprediction\Data\ERA5_7_2"
output_dir = r"D:\pcProject\CATprediction\Data\ERA5_7_Parse"

os.makedirs(output_dir, exist_ok=True)

# ====================== 
# 遍历所有 GRIB 文件
# ======================
for filename in os.listdir(input_dir):
    if filename.endswith(".grib"):
        grib_path = os.path.join(input_dir, filename)

        # 生成输出文件名（去掉扩展名）
        base_name = os.path.splitext(filename)[0]
        csv_path = os.path.join(output_dir, f"{base_name}.csv")
        nc_path = os.path.join(output_dir, f"{base_name}.nc")

        print("\n==============================")
        print(f"📂 正在处理: {filename}")

        try:
            # ======================
            # 1. 读取 GRIB 文件
            # ======================
            print("📖 读取 GRIB...")
            ds = xr.open_dataset(grib_path, engine="cfgrib")

            # ======================
            # 2. 保存 NetCDF
            # ======================
            print("💾 保存 NetCDF...")
            ds.to_netcdf(nc_path)

            # ======================
            # 3. 转 DataFrame
            # ======================
            print("🔄 转换为 DataFrame...")
            df = ds.to_dataframe().reset_index()

            # ======================
            # 4. 保存 CSV
            # ======================
            print("💾 保存 CSV...")
            df.to_csv(csv_path, index=False)

            print(f"✅ 完成: {filename}")
            print(f"📊 数据形状: {df.shape}")

        except Exception as e:
            print(f"❌ 处理失败: {filename}")
            print(f"错误信息: {e}")

print("\n🎉 所有文件处理完成！")