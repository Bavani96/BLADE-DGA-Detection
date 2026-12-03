# BLADE: reproducible code for the DGA unseen-family paper

## Layout
- `src/build_dataset.py` - builds `data/corpus.csv` and `data/benign_ood_opendns.csv` from three public GitHub repos
- `src/features.py` - LEX, BLM (char 4-gram benign LM) and WRD (dictionary segmentation) features
- `src/models.py` - LR-CharNgram, GBM, BLM-OneClass, CharCNN, LSTM, BLADE, ensemble
- `src/run_experiments.py` - known-family and leave-family-group-out CV; writes `results/fold_metrics_seed*.jsonl`
- `src/extra_experiments.py` - learning curve and feature importance
- `src/latency.py` - end-to-end inference latency
- `src/analyze.py`, `src/fig_lc.py` - all tables (CSV) and figures (PNG) in `paper_assets/`

## Reproduce (CPU only, about 1.5 h on 2 cores)
```bash
pip install tldextract lightgbm torch scikit-learn scipy matplotlib wordfreq pandas
mkdir ext && cd ext
git clone --depth 1 https://github.com/baderj/domain_generation_algorithms.git
git clone --depth 1 https://github.com/zer0h/top-1000000-domains.git
git clone --depth 1 https://github.com/opendns/public-domain-lists.git
cd ..
python src/build_dataset.py ext data
for s in 0 1 2; do python src/run_experiments.py --settings $([ $s = 0 ] && echo known,lofo || echo lofo) --seed $s; done
for s in 0 1 2; do python src/run_experiments.py --settings $([ $s = 0 ] && echo known,lofo || echo lofo) --seed $s --crossfit 0 --models proposed --out results_nocf --save_scores 0; done
python src/extra_experiments.py && python src/latency.py
python src/analyze.py && python src/fig_lc.py
```
All paths are relative to the project folder, so the scripts run from wherever you unzip it.

The DGA example files are read as text only; no malware code is executed.
