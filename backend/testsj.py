import pandas as pd

ds = pd.read_csv("live_log.csv");

print(ds.columns)
ll = ds["sampling_interval_ms"]


print(ll.unique())
print(len(ll))

c = 0
for i in ll:
    if i == 5000:
        c = c + 1

print(c)

c = 0
for i in ll:
    if i == 2000:
        c = c + 1

print(c)

c= 0
for i in ll:
    if i == 15000:
        c = c + 1

print(c)