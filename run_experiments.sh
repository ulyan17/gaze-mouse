#!/usr/bin/env bash
# Gaze Mouse — воспроизведение вычислительных экспериментов (Linux).
# Камера и реальная мышь не используются: все данные порождает геометрический симулятор.
#
#   ./run_experiments.sh            полный прогон (≈1.5–2.5 ч на 2 ядрах), графики, отчёт, проверка README
#   ./run_experiments.sh --quick    сокращённый прогон для проверки (≈5–10 мин)
#
# Нужны зависимости из requirements-dev.txt (scipy, plotly — только для экспериментов).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export PYTHONUTF8=1
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
fi
MODE="--full"
[ "${1:-}" = "--quick" ] && MODE="--quick"
"$PY" -c "import scipy, plotly, matplotlib" 2>/dev/null || {
  echo "Не найдены scipy/plotly/matplotlib. Установите: $PY -m pip install -r requirements-dev.txt"; exit 1; }
"$PY" tools/reproduce_experiments.py $MODE
"$PY" tools/generate_figures.py --all
"$PY" tools/build_interactive_report.py
"$PY" tools/build_results_doc.py
"$PY" tools/validate_readme.py
echo "Готово. Таблицы: benchmarks/results/studies, графики: docs/assets/figures и benchmarks/figures,"
echo "интерактивный отчёт: docs/interactive_report.html"
