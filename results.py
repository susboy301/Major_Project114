import pandas as pd

# Load file
file_path = r"C:\Users\Mayoo\Downloads\results.csv"   # adjust your path
df = pd.read_csv(file_path)

# 1️⃣ Strip leading/trailing spaces in column names and text cells
df.columns = df.columns.str.strip()
df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)

# 2️⃣ Round numeric values (optional, fixes floating-point dupes)
#df = df.round(6)

# 3️⃣ Drop exact duplicates
before = len(df)
df = df.drop_duplicates(ignore_index=True)
after = len(df)

print(f"✅ Removed {before - after} duplicate rows.")

# 4️⃣ Save cleaned file
output_path = file_path.replace(".csv", "_cleaned.csv")
df.to_csv(output_path, index=False)
print("Saved to:", output_path)
