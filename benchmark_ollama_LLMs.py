import ollama
import time
import csv
import pandas as pd
import matplotlib.pyplot as plt
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

# Models to benchmark
models = ["mistral:7b", "phi:2.7b"]

# Sample prompts and references for evaluation
benchmarks = [
    {"prompt": "Explain quantum computing in simple terms.",
     "reference": "Quantum computing uses quantum bits to process information in parallel, unlike classical computers."},
    {"prompt": "Summarize the importance of renewable energy.",
     "reference": "Renewable energy is vital for sustainability and reducing carbon emissions."}
]

# CSV file
csv_file = "benchmark_results.csv"
fieldnames = ["model", "prompt", "response", "latency", "bleu", "rougeL"]

# Write CSV header
with open(csv_file, mode="w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

# Initialize BLEU/ROUGE scorers
smooth_fn = SmoothingFunction().method1
rouge_scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

# Run benchmarks
for model in models:
    for b in benchmarks:
        start = time.time()
        response = ollama.chat(model=model, messages=[{"role": "user", "content": b["prompt"]}])
        end = time.time()

        reply = response["message"]["content"].strip()
        latency = round(end - start, 2)

        # Compute BLEU
        bleu = sentence_bleu(
            [b["reference"].split()],
            reply.split(),
            smoothing_function=smooth_fn
        )

        # Compute ROUGE-L
        rouge_scores = rouge_scorer.score(b["reference"], reply)
        rouge_l = rouge_scores["rougeL"].fmeasure

        row = {
            "model": model,
            "prompt": b["prompt"],
            "response": reply,
            "latency": latency,
            "bleu": bleu,
            "rougeL": rouge_l,
        }

        # Append row to CSV
        with open(csv_file, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(row)

        print(f"[{model}] {b['prompt']}")
        print(f"Response: {reply[:100]}...\nLatency: {latency}s | BLEU: {bleu:.3f} | ROUGE-L: {rouge_l:.3f}\n")

# Load into Pandas for summary
df = pd.read_csv(csv_file, encoding="utf-8")

# Add summary row (averages)
summary = {
    "model": "AVERAGE",
    "prompt": "",
    "response": "",
    "latency": df["latency"].mean(),
    "bleu": df["bleu"].mean(),
    "rougeL": df["rougeL"].mean(),
}
df = pd.concat([df, pd.DataFrame([summary])], ignore_index=True)
df.to_csv(csv_file, index=False, encoding="utf-8")

print("\n=== Final Benchmark Summary ===")
print(df)

# Matplotlib chart: Latency vs BLEU/ROUGE
for metric in ["bleu", "rougeL"]:
    plt.figure(figsize=(6,4))
    for model in df["model"].unique():
        if model == "AVERAGE": continue
        subset = df[df["model"] == model]
        plt.scatter(subset["latency"], subset[metric], label=model, s=80)

    plt.xlabel("Latency (seconds)")
    plt.ylabel(metric.upper())
    plt.title(f"Latency vs {metric.upper()} Score")
    plt.legend()
    plt.grid(True)
    plt.show()
