import pandas as pd 
import matplotlib.pyplot as plt 

df = pd.read_csv("gpu_model_run.csv")
df2 = pd.read_csv("gpu_throughput.csv")

ttft_p99 = df.groupby('concurrency')['TTFT'].quantile('0.99')
e2e_p99 = df.groupby('concurrency')['total_time'].quantile('0.99')


plt.figure(figsize=(7, 4))
ttft_p99.plot(kind="line", color='red')
plt.title('Concurrency vs p99 TTFT')
plt.xlabel('Concurrency')
plt.ylabel('TTFT (99 quartile)')
plt.grid(True)
plt.tight_layout()

plt.figure(figsize=(7, 4))
e2e_p99.plot(kind="line", color='b')
plt.title('Concurrency vs p99 total time')
plt.xlabel('Concurrency')
plt.ylabel('total time (99 quartile)')
plt.grid(True)
plt.tight_layout()

plt.figure(figsize=(7, 4))
df2.plot(kind="line", x='concurrency', y='throughput', color='black')
plt.title('Concurrency vs throughput')
plt.xlabel('Concurrency')
plt.ylabel('throughput')
plt.grid(True)
plt.tight_layout()

plt.show()