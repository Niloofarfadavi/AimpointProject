import pandas as pd
from ortools.linear_solver import pywraplp

# 1) Load data
df = pd.read_csv(r"C:\Users\Niloofar\Dropbox\My PC (DESKTOP-34SOITV)\Desktop\carsopt.txt", sep=";")

# 2) Remove type row
df = df[df["Model"] != "STRING"].copy()

# 3) Convert MPG to numeric
df["MPG"] = pd.to_numeric(df["MPG"], errors="coerce")

# 4) Clean vehicle names
vehicle_fix = {
    "Elektric": "Electric",
    "Electirc": "Electric",
    "Eletric": "Electric",
    "Compcat": "Compact",
    "Lux": "Luxury"
}



df["Vehicle"] = df["Vehicle"].replace(vehicle_fix)

# Blank Vehicle rows that start with V are Vans
df.loc[df["Vehicle"].isna() & df["Model"].str.startswith("V-"), "Vehicle"] = "Van"
df.loc[df["Vehicle"].astype(str).str.strip() == "", "Vehicle"] = "Van"

# 5) Remove bad MPG values
# 3600, 400, and 0 are obvious data errors
df = df[(df["MPG"] > 0) & (df["MPG"] < 200)].copy()

# 6) Average MPG by vehicle type
mpg = df.groupby("Vehicle")["MPG"].mean()

print("Average MPG inputs:")
print(mpg)

# 7) Optimization inputs
types = ["Electric", "Compact", "Intermediate", "Luxury", "Truck", "Van"]

profit = {
    "Electric": 150,
    "Compact": 225,
    "Intermediate": 250,
    "Luxury": 500,
    "Truck": 400,
    "Van": 200
}

max_sales = {
    "Electric": 600,
    "Compact": 400,
    "Intermediate": 300,
    "Luxury": 225,
    "Truck": 225,
    "Van": 100
}

# 8) Build LP
solver = pywraplp.Solver.CreateSolver("GLOP")

x = {}
for t in types:
    x[t] = solver.NumVar(0, max_sales[t], t)

# Total production capacity
solver.Add(sum(x[t] for t in types) <= 1300)

# Facility capacities
solver.Add(x["Electric"] + x["Compact"] <= 680)
solver.Add(x["Intermediate"] + x["Luxury"] <= 430)
solver.Add(x["Truck"] + x["Van"] <= 315)

# Marketing rule: Electric + Compact at least half of car production
solver.Add(x["Electric"] + x["Compact"] >= x["Intermediate"] + x["Luxury"])

# Average fleet MPG at least 30
solver.Add(
    sum(mpg[t] * x[t] for t in types)
    >= 30 * sum(x[t] for t in types)
)

# Objective
solver.Maximize(sum(profit[t] * x[t] for t in types))

# 9) Solve
status = solver.Solve()

if status == pywraplp.Solver.OPTIMAL:
    print("\nOptimal production plan, in thousands:")
    total = 0
    for t in types:
        val = x[t].solution_value()
        total += val
        print(f"{t}: {val:.2f}")

    max_profit = solver.Objective().Value()
    electric = x["Electric"].solution_value()
    electric_pct = electric / total * 100

    print(f"\nMaximum profit: {max_profit:.2f}")
    print(f"Total production: {total:.2f} thousand vehicles")
    print(f"Electric cars produced: {electric:.2f} thousand vehicles")
    print(f"Electric percentage of total production: {electric_pct:.2f}%")

else:
    print("No optimal solution found.")