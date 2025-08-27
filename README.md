# LLM Benchmarking with Ollama 🚀

This project benchmarks different **local LLMs (Large Language Models)** running via [Ollama](https://ollama.ai).  
It evaluates models like **Mistral** and **Phi** on sample prompts, measuring their **latency, BLEU score, and ROUGE-L score**.  

The results are stored in a CSV file and visualized using **Matplotlib**.  

---

## 📌 Features
- Run benchmarks across multiple models locally using **Ollama**  
- Measure **response latency** for each model  
- Evaluate output quality using **BLEU** and **ROUGE-L** metrics  
- Save results into a **CSV file** for later analysis  
- Generate scatter plots (Latency vs BLEU/ROUGE) for visual comparison  

---

## 🛠️ Requirements
Install the following dependencies before running:

```bash
pip install ollama pandas matplotlib nltk rouge-score
```

Make sure you also have **Ollama** installed and the required models pulled:

```bash
ollama pull mistral:7b
ollama pull phi:2.7b
```

---

## ▶️ Usage
Run the script:

```bash
python benchmark_ollama_LLMs.py
```

It will:
1. Query each model with predefined prompts  
2. Log responses, BLEU, ROUGE, and latency into `benchmark_results.csv`  
3. Append an average row for summary  
4. Display visual charts of the results  

---

## 📂 Output
- **benchmark_results.csv** → Stores detailed benchmark results  
- **Matplotlib scatter plots** → Latency vs BLEU/ROUGE visualization  

Example output row:

| model      | prompt                                | latency | BLEU  | ROUGE-L |
|------------|----------------------------------------|---------|-------|---------|
| mistral:7b | Explain quantum computing in simple... | 3.42s   | 0.67  | 0.72    |

---

## 📊 Metrics Explained
- **Latency (s):** Time taken for the model to respond  
- **BLEU Score:** Measures similarity with reference text (precision-based)  
- **ROUGE-L Score:** Measures overlap with reference text (recall-based)  

---

## 📺 YouTube Tutorial
This project is explained in detail on my YouTube channel:  
👉 https://www.youtube.com/@pyronixtechlab
