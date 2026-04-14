#!/usr/bin/env python3
import json
import os
import random
import time
import torch
import timesfm

from crypto_comparison import (
    _device, fetch_prices, run_backtest, run_icf_backtest, 
    inject_lora, plot_comparison_metrics,
    plot_forecast_windows_three, plot_error_analysis_multi,
    plot_cumulative_error, plot_radar
)
from timesfm.timesfm_icf import TimesFM_ICF_torch, ICFConfig
from timesfm import ForecastConfig

# Colors / Labels for 5 methods
METHODS_5 = ("zero_shot", "lora", "icf_inference", "icf_trained_nope", "icf_improved")
LABELS_5 = ("Base", "LoRA", "ICF (Inf-NoPE)", "ICF (NoPE-Trained)", "ICF (Multi-Asset)")
COLORS_5 = ("#7f7f7f", "#2ca02c", "#ff7f0e", "#1f77b4", "#d62728")

def load_lora_weights(model: torch.nn.Module, path: str):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    # LoRA layer keys might not perfectly match if it's stored differently, handle:
    model.load_state_dict(state, strict=False)

def _load_icf_checkpoint(icf_model, path):
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "model" in state:
        icf_model.model.load_state_dict(state["model"], strict=False)
    else:
        # Finetune crypto saves raw module weights directly into the dict without "model" root
        icf_model.model.load_state_dict(state, strict=False)
    return icf_model

def run_all_comparison():
    ticker = "BTC-USD"
    interval = "1d"
    context_len = 512
    pred_len = 30
    k_examples = 20
    seed = 0
    results_dir = "results/icf_comparison_5way"
    os.makedirs(results_dir, exist_ok=True)
    device = _device()

    prices = fetch_prices(ticker, interval)
    fc = ForecastConfig(max_context=context_len, max_horizon=pred_len, normalize_inputs=True, force_flip_invariance=True)

    backtests = {}

    print("1. Base Zero-Shot")
    zs = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    zs.compile(fc)
    backtests["zero_shot"] = run_backtest(zs, prices, context_len, pred_len, 0.2)
    # clean memory
    import gc
    del zs
    gc.collect()

    print("\n2. LoRA")
    model_lora = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    inject_lora(model_lora.model, 8, 16.0, "attention", 0.05)
    model_lora.model.to(device)
    load_lora_weights(model_lora.model, "results/lora_v7/btc_usd_lora.pt")
    model_lora.compile(fc)
    backtests["lora"] = run_backtest(model_lora, prices, context_len, pred_len, 0.2)
    del model_lora
    gc.collect()

    print("\n3. ICF Inference (NoPE)")
    icf1 = TimesFM_ICF_torch.from_pretrained_base("google/timesfm-2.5-200m-pytorch")
    icf1.model.to(device)
    icf1.model.train(False)
    # the ICConfig defaults to NOPE internally within forecast
    rng1 = random.Random(seed)
    backtests["icf_inference"] = run_icf_backtest(icf1, prices, context_len, pred_len, k_examples, 0.2, rng1, batch_size=8)
    del icf1
    gc.collect()

    print("\n4. ICF Trained (NoPE)")
    icf2 = TimesFM_ICF_torch.from_pretrained_base("google/timesfm-2.5-200m-pytorch")
    icf2 = _load_icf_checkpoint(icf2, "results/icf_trained_nope/btc_usd_icf_nope.pt")
    icf2.model.to(device)
    icf2.model.train(False)
    rng2 = random.Random(seed+1)
    backtests["icf_trained_nope"] = run_icf_backtest(icf2, prices, context_len, pred_len, k_examples, 0.2, rng2, batch_size=8)
    del icf2
    gc.collect()

    print("\n5. ICF Improved (Multi-Asset/RevIN)")
    icf3 = TimesFM_ICF_torch.from_pretrained_base("google/timesfm-2.5-200m-pytorch")
    icf3 = _load_icf_checkpoint(icf3, "results/icf_multi_improved/btc_usd_icf_nope.pt")
    icf3.model.to(device)
    icf3.model.train(False)
    rng3 = random.Random(seed+2)
    backtests["icf_improved"] = run_icf_backtest(icf3, prices, context_len, pred_len, k_examples, 0.2, rng3, batch_size=8)
    del icf3
    gc.collect()

    summary = {k: {"mse": v["mse"], "mae": v["mae"], "dir_acc": v["dir_acc"]} for k, v in backtests.items()}
    out_json = {
        "ticker": ticker,
        "k_examples": k_examples,
        "methods": summary
    }
    with open(os.path.join(results_dir, "comparison_results.json"), "w") as f:
        json.dump(out_json, f, indent=2)

    plot_comparison_metrics(summary, METHODS_5, LABELS_5, COLORS_5, results_dir, ticker)
    # Since plot_forecast_windows_three handles any tuple arbitrarily
    plot_forecast_windows_three(backtests, METHODS_5, LABELS_5, COLORS_5, results_dir, ticker)
    plot_error_analysis_multi(backtests, METHODS_5, LABELS_5, COLORS_5, results_dir, ticker)
    plot_cumulative_error(backtests, METHODS_5, LABELS_5, COLORS_5, results_dir, ticker)
    plot_radar(backtests, METHODS_5, LABELS_5, COLORS_5, results_dir, ticker)

if __name__ == "__main__":
    run_all_comparison()
