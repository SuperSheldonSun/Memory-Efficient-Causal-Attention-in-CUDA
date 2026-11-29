#!/usr/bin/env bash
# push 之前跑一遍：确认 ncu 报告、图片、Pythia 精度和大 N 显存结果都在，而且都能提交到 GitHub
# 用法：bash scripts/check_results.sh   （有问题时最后打印 SOME CHECKS FAILED 并返回非 0）
set -uo pipefail
cd "$(dirname "$0")/.."
status=0

# ncu 原始报告：每个 dtype 17 个（v1、v2、12 个 V3 配置、3 个消融）
echo "== ncu reports =="
for dtype in fp32 fp16; do
  report_count=$(ls results/ncu/ncu_*_${dtype}.ncu-rep 2>/dev/null | wc -l)
  summary_count=$(ls results/ncu_summary_*_${dtype}.csv 2>/dev/null | wc -l)
  echo "${dtype}: ${report_count} .ncu-rep, ${summary_count} summary csv"
  if [ "${report_count}" -ne 17 ] || [ "${summary_count}" -ne 17 ]; then
    echo "FAIL: expected 17 ncu reports and 17 summaries for ${dtype}"; status=1
  fi
done

# nsys 原始报告
echo "== nsys reports =="
for file in results/nsys_kernels.nsys-rep results/nsys_pythia.nsys-rep; do
  if [ -s "${file}" ]; then echo "ok  ${file}"; else echo "FAIL: missing ${file}"; status=1; fi
done

# 图片
echo "== figures =="
figure_count=$(ls report/figures/*.png 2>/dev/null | wc -l)
ls report/figures/*.png 2>/dev/null
if [ "${figure_count}" -eq 0 ]; then echo "FAIL: no figures in report/figures (run python scripts/make_figures.py)"; status=1; fi

# Pythia 精度：参考 perplexity 不能是 NaN
echo "== pythia accuracy =="
if [ -f results/pythia_accuracy.csv ]; then
  grep "perplexity_reference\|perplexity_custom\|top1_agreement" results/pythia_accuracy.csv
  if grep "perplexity_reference\|perplexity_custom\|logits_max_abs_err" results/pythia_accuracy.csv | grep -qi "nan"; then
    echo "FAIL: NaN found in pythia_accuracy.csv"; status=1
  fi
else
  echo "FAIL: results/pythia_accuracy.csv missing"; status=1
fi

# 大 N 显存：benchmark 里的结果和单独进程的核实结果
echo "== large-N memory (B=1, H=8, N=16384) =="
grep -E "^(v1|v2|explicit),(fp32|fp16),1,8,16384," results/kernels.csv || echo "FAIL: no 16384 rows in kernels.csv"
if [ -f results/memory_probe.csv ]; then
  head -1 results/memory_probe.csv
  grep -E ",1,8,16384," results/memory_probe.csv
else
  echo "FAIL: results/memory_probe.csv missing (run bash profile/run_memory_probe.sh)"; status=1
fi

# GitHub 单文件上限 100 MiB；另外确认这些文件没有被 .gitignore 忽略
echo "== git =="
large_files=$(find results report -type f -size +95M 2>/dev/null)
if [ -n "${large_files}" ]; then echo "FAIL: files over 95 MiB:"; echo "${large_files}"; status=1; fi
ignored_files=$(find results report -type f 2>/dev/null | git check-ignore --stdin)
if [ -n "${ignored_files}" ]; then echo "WARNING: ignored by .gitignore:"; echo "${ignored_files}"; fi
du -sh results report 2>/dev/null

if [ "${status}" -eq 0 ]; then echo "ALL CHECKS PASSED"; else echo "SOME CHECKS FAILED"; fi
exit "${status}"
