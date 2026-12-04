import pandas as pd 
import matplotlib.pyplot as plt 

Qwen_7b_control = pd.read_csv("results/a5000/Qwen_7b_control.csv")
Qwen_7b_long_in = pd.read_csv("results/a5000/Qwen_7b_long_in.csv")
Qwen_7b_short_in = pd.read_csv("results/a5000/Qwen_7b_short_in.csv")
Qwen_7b_control_AWQ = pd.read_csv("results/a5000/Qwen_7b_AWQ_control.csv")
Qwen_7b_long_in_AWQ = pd.read_csv("results/a5000/Qwen_7b_AWQ_long_in.csv")
Qwen_7b_short_in_AWQ = pd.read_csv("results/a5000/Qwen_7b_AWQ_short_in.csv")

Qwen_7b_answers = pd.read_csv("results/a5000/Qwen_Qwen2.5-7B-Instruct_results.csv")
Qwen_7b_AWQ_answers = pd.read_csv("results/a5000/Qwen_Qwen2.5-7B-Instruct-AWQ_results.csv")

a5000_sweep_summary = pd.read_csv("results/a5000/a5000_sweep_summary.csv")


fp16_summary = a5000_sweep_summary[a5000_sweep_summary['model'] == 'Qwen/Qwen2.5-7B-Instruct']

concurrency_vs_tot_throughput = fp16_summary.pivot(index = 'concurrency', columns = 'workload', values = 'total_throughput_tok_s')
concurrency_vs_output_throughput = fp16_summary.pivot(index = 'concurrency', columns = 'workload', values = 'output_throughput_tok_s')

concurrency_vs_ttft_p99 = fp16_summary.pivot(index = 'concurrency', columns = 'workload', values = 'ttft_p99_s')
concurrency_vs_ttft_p50 = fp16_summary.pivot(index='concurrency', columns='workload', values='ttft_p50_s')


"""
plt.figure(figsize=(7, 4))
concurrency_vs_tot_throughput.plot(kind="line", color=['red','blue','green'])
plt.title('Concurrency vs total throughput')
plt.xlabel('Concurrency')
plt.ylabel('Total throughput')
plt.grid(True)
plt.tight_layout()

plt.figure(figsize=(7, 4))
concurrency_vs_output_throughput.plot(kind="line", color=['red','blue','green'])
plt.title('Concurrency vs output throughput')
plt.xlabel('Concurrency')
plt.ylabel('output throughput')
plt.grid(True)
plt.tight_layout()
"""

"""
fig, ax = plt.subplots(figsize=(7, 4))
concurrency_vs_ttft_p99.add_suffix(' p99').plot(ax=ax, color=['red','blue','green'])
concurrency_vs_ttft_p50.add_suffix(' p50').plot(ax=ax, color=['red','blue','green'], linestyle='--')

ax.set_xscale('log', base=2)
ax.set_yscale('log')
ax.set_title('Concurrency vs TTFT (p50 dashed, p99 solid)')
ax.set_xlabel('Concurrency')
ax.set_ylabel('TTFT (s)')
ax.grid(True, which='both', alpha=0.3)
fig.tight_layout()
plt.show()
"""


combined_fp16 = (
    pd.concat([Qwen_7b_control, Qwen_7b_long_in, Qwen_7b_short_in], keys=['control', 'long_in', 'short_in'])
    .reset_index(level=0)
    .rename(columns={'level_0': 'source'})
    )

"""
concurrency_vs_median_decode = combined_fp16.pivot_table(index='concurrency', columns='workload', values = 'tokens_per_sec', aggfunc='median')
ax = concurrency_vs_median_decode.plot(kind="line", color=['red','blue','green'], figsize=(7, 4))
ax.set_xscale('log', base=2)
#ax.set_yscale('log')
ax.set_title('Concurrency vs per-user decode')
ax.set_xlabel('Concurrency')
ax.set_ylabel('Per-user decode (tokens/s)')
ax.grid(True, which='both', alpha=0.3)
plt.tight_layout()
plt.show()
"""


combined_quantized = (
    pd.concat([Qwen_7b_control_AWQ, Qwen_7b_long_in_AWQ, Qwen_7b_short_in_AWQ], keys=['control', 'long_in', 'short_in'])
    .reset_index(level=0)
    .rename(columns={'level_0': 'source'})
    )

all_combined = (
    pd.concat([combined_fp16, combined_quantized], keys = ['fp16', 'quantized'])
    .reset_index(level=0)
    .rename(columns={'level_0':'model'})
)

concurrency_v_throughput_control = a5000_sweep_summary[a5000_sweep_summary['workload'] == 'control'].pivot(index='concurrency', columns='model', values = 'total_throughput_tok_s')
speedup_ratio_control = concurrency_v_throughput_control['Qwen/Qwen2.5-7B-Instruct-AWQ'] / concurrency_v_throughput_control['Qwen/Qwen2.5-7B-Instruct']

concurrency_v_throughput_long_in = a5000_sweep_summary[a5000_sweep_summary['workload'] == 'long_in'].pivot(index='concurrency', columns='model', values = 'total_throughput_tok_s')
speedup_ratio_long_in = concurrency_v_throughput_long_in['Qwen/Qwen2.5-7B-Instruct-AWQ'] / concurrency_v_throughput_long_in['Qwen/Qwen2.5-7B-Instruct']

concurrency_v_throughput_short_in = a5000_sweep_summary[a5000_sweep_summary['workload'] == 'short_in'].pivot(index='concurrency', columns='model', values = 'total_throughput_tok_s')
speedup_ratio_short_in = concurrency_v_throughput_short_in['Qwen/Qwen2.5-7B-Instruct-AWQ'] / concurrency_v_throughput_short_in['Qwen/Qwen2.5-7B-Instruct']


fig, axes = plt.subplots(1, 3, figsize=(16, 4))

axes[0].set_xscale('log', base=2)
axes[1].set_xscale('log', base=2)
axes[2].set_xscale('log', base=2)


speedup_ratio_control.plot(kind="line", color=['red'], marker='o', ax=axes[0])
axes[0].set_title('Concurrency vs speedup ratio: control')
axes[0].set_xlabel('Concurrency')
axes[0].set_ylabel('speedup ratio')
axes[0].grid(True)

speedup_ratio_long_in.plot(kind="line", color=['blue'], marker='o', ax=axes[1])
axes[1].set_title('Concurrency vs speedup ratio: long in')
axes[1].set_xlabel('Concurrency')
axes[1].set_ylabel('speedup ratio')
axes[1].grid(True)


speedup_ratio_short_in.plot(kind="line", color=['green'], marker='o', ax=axes[2])
axes[2].set_title('Concurrency vs speedup ratio: short in')
axes[2].set_xlabel('Concurrency')
axes[2].set_ylabel('speedup ratio')
axes[2].grid(True)

plt.tight_layout()
plt.show()


Qwen_answers_correct = Qwen_7b_answers['correct'].mean()
Qwen_AWQ_answers_correct = Qwen_7b_AWQ_answers['correct'].mean()

Qwen_no_response = Qwen_7b_answers['no_answer'].sum()
Qwen_AWQ_no_response = Qwen_7b_AWQ_answers['no_answer'].sum()

Qwen_truncated = (Qwen_7b_answers['finish_reason'] == 'truncated').sum()
Qwen_AWQ_truncated = (Qwen_7b_AWQ_answers['finish_reason'] == 'truncated').sum()

data = [
    {'model': 'Qwen/Qwen2.5-7B-Instruct', 'correct': Qwen_answers_correct, 'no_response': Qwen_no_response, 'truncated': Qwen_truncated},
    {'model': 'Qwen/Qwen2.5-7B-Instruct-AWQ', 'correct': Qwen_AWQ_answers_correct, 'no_response': Qwen_AWQ_no_response, 'truncated': Qwen_AWQ_truncated}
]

summary_df = pd.DataFrame(data)
print(summary_df)

