import pandas as pd

# 1. Load the Excel file into a DataFrame
file_path = "/root/amour-fusion/data/private/patients_export_u-xuong-viem-nhiem-chan-thuong-thoai-hoa-chuyen-hoa_2026-07-09T13-26-40.xlsx"
df = pd.read_excel(file_path)

# 2. Create a boolean mask for blank values (handles NaN and empty strings)
blank_condition = df['Unnamed: 10'].isna() | (df['Unnamed: 10'].astype(str).str.strip() == '')

# 3. Count how many rows are blank
blank_count = blank_condition.sum()
print(f"Total rows where TongKetBenhAn_ChanDoanXacDinh is blank: {blank_count}\n")

# 4. Filter the DataFrame to get only the blank rows
blank_df = df[blank_condition]

# 5. Print the head 50 rows of this filtered data
# (Using pd.option_context to ensure all 50 rows display without being truncated)
with pd.option_context('display.max_rows', 50):
    print(blank_df.head(50))
print(df.columns)