#!/usr/bin/env bash
# Environment check, data, features, GPU training, evaluation, tests, API + UI, screenshots, summary.
# Works in Git Bash (Windows) and Linux/macOS.
# Options: --skip-install     Env: VENV_DIR, TORCH_INDEX_URL
set -euo pipefail
cd "$(dirname "$0")"

# Re-run through tee so the log is complete and the exit code survives.
if [ -z "${E2E_LOGGING:-}" ]; then
  mkdir -p outputs/logs
  set +e
  E2E_LOGGING=1 bash ./run_end_to_end.sh "$@" 2>&1 | tee outputs/logs/e2e_execution.log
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
  MINGW*|MSYS*|CYGWIN*) VENV_DIR="${VENV_DIR:-$HOME/.venvs/uplift-retention}"; BIN=Scripts; SYS_PY="py -3.12" ;;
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

# Loggers append; start each run clean.
rm -f outputs/logs/pipeline.log outputs/logs/api.log

echo "== environment";   "$PY" -m src.utils.gpu_check
echo "== data";          "$PY" -m src.data.generate_synthetic_data
echo "== features";      "$PY" -m src.features.feature_engineering
echo "== training: DML"; "$PY" -m src.models.dml_uplift
echo "== training: DragonNet"; "$PY" -m src.models.dragonnet_gpu
echo "== evaluation";    "$PY" -m src.evaluation.uplift_metrics
echo "== plots";         "$PY" -m src.evaluation.plot_generator
echo "== flow report";   "$PY" -m src.evaluation.flow_report
echo "== tests";         "$PY" -m pytest -q 2>&1 | tee outputs/logs/pytest.log
# Starts the API and the dashboard in the background, captures them and shuts both down.
echo "== screenshots";   "$PY" tests/capture_screenshots.py

echo "== verifying artifacts"
missing=0
for f in \
  data/{guests,hosts}_{train,val,test}.{parquet,csv} data/markets.csv \
  models/{guest,host}_{causal_forest,xlearner}.joblib models/{guest,host}_dragonnet.pt \
  feature_viz/{guest_friction_vs_cate_heatmap,host_price_delta_churn_curve,propensity_score_overlap,archetype_segment_distribution}.png \
  plots/{guest,host}_qini_and_uplift_curves.png \
  plots/{policy_net_margin_comparison,budget_pareto_frontier,cate_feature_importance_shap}.png \
  metrics/flow_report.json screenshots/flow_overall.png screenshots/ui_tab0_flow.png \
  screenshots/ui_tab{1_overview,2_guest,3_host,4_optimizer,5_evaluation,6_math}.png \
  screenshots/{flask_swagger,flask_swagger_score}.png \
  metrics/evaluation_metrics.json metrics/{cate_accuracy,ranking_metrics,policy_comparison,pareto_frontier}.csv \
  logs/{pipeline,api,pytest}.log
do
  if [ ! -s "outputs/$f" ]; then echo "MISSING or empty: outputs/$f"; missing=1; fi
done
# One screenshot per flow stage, named after the stages in src/evaluation/flow_report.py.
for f in $("$PY" -c "from src.evaluation.flow_report import STAGES
print(' '.join(f'flow_{s}_{n:02d}_{k}.png' for s in ('guest','host') for n, (k, _) in enumerate(STAGES, 1)))" | tr -d '\r'); do
  if [ ! -s "outputs/screenshots/$f" ]; then echo "MISSING or empty: outputs/screenshots/$f"; missing=1; fi
done
[ "$missing" -eq 0 ] || exit 1

echo "== summary"
"$PY" - <<'PYEOF'
import pandas as pd
table = pd.read_csv("outputs/metrics/policy_comparison.csv")
print(table[["side", "policy", "true_value", "doubly_robust", "true_spend_total", "treated_share",
             "false_targeting_rate"]].round(3).to_string(index=False))
PYEOF
echo "== done: all artifacts present"
