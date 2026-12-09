#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
status=0

echo "== ncu reports =="
for dtype in fp32 fp16; do
  report_count=$(ls results/ncu/ncu_*_${dtype}.ncu-rep 2>/dev/null | wc -l)
  summary_count=$(ls results/ncu_summary_*_${dtype}.csv 2>/dev/null | wc -l)
  echo "${dtype}: ${report_count} .ncu-rep, ${summary_count} summary csv"
  if [ "${report_count}" -ne 17 ] || [ "${summary_count}" -ne 17 ]; then
    echo "FAIL: expected 17 ncu reports and 17 summaries for ${dtype}"; status=1
  fi
done

echo "== nsys reports =="
for file in results/nsys_kernels.nsys-rep results/nsys_pythia.nsys-rep; do
  if [ -s "${file}" ]; then echo "ok  ${file}"; else echo "FAIL: missing ${file}"; status=1; fi
done

echo "== pythia accuracy =="
if [ -f results/pythia_accuracy.csv ]; then
  grep "perplexity_reference\|perplexity_custom\|top1_agreement" results/pythia_accuracy.csv
  if grep "perplexity_reference\|perplexity_custom\|logits_max_abs_err" results/pythia_accuracy.csv | grep -qi "nan"; then
    echo "FAIL: NaN found in pythia_accuracy.csv"; status=1
  fi
else
  echo "FAIL: results/pythia_accuracy.csv missing"; status=1
fi

echo "== large-N memory (B=1, H=8, N=16384) =="
grep -E "^(v1|v2|explicit),(fp32|fp16),1,8,16384," results/kernels.csv || echo "FAIL: no 16384 rows in kernels.csv"
if [ -f results/memory_probe.csv ]; then
  head -1 results/memory_probe.csv
  grep -E ",1,8,16384," results/memory_probe.csv
else
  echo "FAIL: results/memory_probe.csv missing (run bash profile/run_memory_probe.sh)"; status=1
fi

echo "== git =="
large_files=$(find results -type f -size +95M 2>/dev/null)
if [ -n "${large_files}" ]; then echo "FAIL: files over 95 MiB:"; echo "${large_files}"; status=1; fi
ignored_files=$(find results -type f 2>/dev/null | git check-ignore --stdin)
if [ -n "${ignored_files}" ]; then echo "WARNING: ignored by .gitignore:"; echo "${ignored_files}"; fi
du -sh results 2>/dev/null

if [ "${status}" -eq 0 ]; then echo "ALL CHECKS PASSED"; else echo "SOME CHECKS FAILED"; fi
exit "${status}"
