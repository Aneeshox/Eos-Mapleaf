import re
import pandas as pd
import matplotlib.pyplot as plt

# Change this to your text file name
input_file = "rocketpy/aegis_rocketpy/PBB_IREC_2026.txt"

# Output CSV file
output_file = "parsed_data.csv"

pattern = re.compile(r"^(TC|PT)@(\d+):\s*(.*?)\s*\((\d+)\)")

rows = []

with open(input_file, "r") as file:
    for line in file:
        line = line.strip()

        match = pattern.match(line)
        if not match:
            continue

        source = match.group(1)
        sample_number = int(match.group(2))
        values_text = match.group(3)
        time_ms = int(match.group(4))

        values = [
            float(x)
            for x in re.findall(r"[-+]?\d+(?:\.\d+)?", values_text)
        ]

        row = {
            "time_ms": time_ms,
            "source": source,
            "sample_number": sample_number,
            "TC1": None,
            "TC2": None,
            "TC3": None,
            "PT1": None,
            "PT2": None,
        }

        if source == "TC":
            row["TC1"] = values[0]
            row["TC2"] = values[1]
            row["TC3"] = values[2]

        elif source == "PT":
            row["PT1"] = values[0]
            row["PT2"] = values[1]

        rows.append(row)

df = pd.DataFrame(rows)

df = df.sort_values("time_ms")

# df.to_csv(output_file, index=False)

print(df)
# print(f"\nSaved parsed data to: {output_file}")

# Plot TC data
tc_df = df[df["source"] == "TC"]

plt.figure()
plt.plot(tc_df["time_ms"], tc_df["TC1"], label="TC1")
plt.plot(tc_df["time_ms"], tc_df["TC2"], label="TC2")
plt.plot(tc_df["time_ms"], tc_df["TC3"], label="TC3")
plt.xlabel("Time ms")
plt.ylabel("Temperature")
plt.title("Thermocouple Data")
plt.legend()
plt.grid(True)
plt.show()

# Plot PT data
pt_df = df[df["source"] == "PT"]

plt.figure()
plt.plot(pt_df["time_ms"], pt_df["PT1"], label="PT1")
plt.plot(pt_df["time_ms"], pt_df["PT2"], label="PT2")
plt.xlabel("Time ms")
plt.ylabel("Pressure")
plt.title("Pressure Transducer Data")
plt.legend()
plt.grid(True)
plt.show()