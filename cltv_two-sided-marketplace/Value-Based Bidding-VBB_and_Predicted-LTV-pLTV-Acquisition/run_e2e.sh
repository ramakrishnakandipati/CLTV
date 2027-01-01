#!/usr/bin/env bash
# Install, generate data, train, simulate, plot, test, screenshot and verify.
# Works in Git Bash (Windows) and Linux/macOS.
# Options: --skip-install     Env: VENV_DIR, TORCH_INDEX_URL
set -euo pipefail
cd "$(dirname "$0")"

# Re-run through tee so the log is complete and the exit code survives.
if [ -z "${E2E_LOGGING:-}" ]; then
  mkdir -p outputs/logs
  set +e
  E2E_LOGGING=1 bash ./run_e2e.sh "$@" 2>&1 | tee outputs/logs/e2e_execution.log
  exit "${PIPESTATUS[0]}"
fi

SKIP_INSTALL=0
for arg in "$@"; do
  case "$arg" in
    --skip-install) SKIP_INSTALL=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

# Windows limits paths to 260 characters by default and torch nests deeply,
# so the virtual environment lives in a short path there.
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) VENV_DIR="${VENV_DIR:-$HOME/.venvs/vbb-pltv}"; BIN=Scripts; SYS_PY="py -3.12" ;;
  *) VENV_DIR="${VENV_DIR:-.venv}"; BIN=bin; SYS_PY="python3" ;;
esac
if [ ! -d "$VENV_DIR" ]; then $SYS_PY -m venv "$VENV_DIR"; SKIP_INSTALL=0; fi
PY="$VENV_DIR/$BIN/python"

if [ "$SKIP_INSTALL" -eq 0 ]; then
  echo "== installing dependencies"
  if command -v nvidia-smi >/dev/null 2>&1; then
    "$PY" -m pip install -q torch --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
  fi
  "$PY" -m pip install -q -r requirements.txt
  "$PY" -m playwright install chromium
fi

# Logs are appended by the application loggers; start each run clean.
rm -f outputs/logs/pipeline_execution.log outputs/logs/flask_api.log

echo "== data";        "$PY" -m src.data.generate_synthetic_data
echo "== training";    "$PY" -m src.models.train_pipeline
echo "== auction";     "$PY" -m src.bidding.auction_simulator
echo "== plots";       "$PY" -m src.evaluation.generate_plots
echo "== flow report"; "$PY" -m src.evaluation.flow_report
echo "== tests";       "$PY" -m pytest -q
echo "== screenshots"; "$PY" tests/capture_screenshots.py

echo "== verifying artifacts"
missing=0
for f in \
  data/{guests,hosts}_{train,val,test}.parquet data/markets.parquet data/host_month_panel.parquet \
  models/{guest,host}_multitask.pt models/{guest,host}_{event,cont,value}_xgb.json models/host_scalar_xgb.json \
  models/host_gbv_baseline_xgb.json models/calibrators.pkl models/feature_schema.json models/markets.json \
  plots/{guest_calibration_and_lift,host_scarcity_and_survival,auction_counterfactual_roi,value_quantization_distribution}.png \
  feature_visualizations/{guest,host}_{shap_summary,feature_importance,partial_dependence}.png \
  screenshots/{flask_swagger,flask_swagger_predict}.png \
  screenshots/ui_tab{1_overview,2_guest,3_host,4_auction,5_diagnostics,6_adjustments}.png \
  metrics/{evaluation_metrics.json,decile_calibration.csv,auction_lift_summary.json} \
  logs/{pipeline_execution.log,flask_api.log,training_history.json}
do
  if [ ! -s "outputs/$f" ]; then echo "MISSING or empty: outputs/$f"; missing=1; fi
done
# One screenshot per flow stage, named after the stages defined in src/bidding/flow.py.
for f in $("$PY" -c "from src.bidding.flow import STAGES as S
print(' '.join(f'flow_{side}_{n:02d}_{k}.png' for side in S for n, (k, _) in enumerate(S[side], 1)), 'flow_overall.png')" | tr -d '\r'); do
  if [ ! -s "outputs/screenshots/$f" ]; then echo "MISSING or empty: outputs/screenshots/$f"; missing=1; fi
done
[ "$missing" -eq 0 ] || exit 1
echo "== done: all artifacts present"
