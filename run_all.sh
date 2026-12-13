#!/usr/bin/env bash
# run_all.sh — полный прогон ML-пайплайна и запуск Streamlit-дашборда.
#
# Скрипт последовательно запускает оркестратор этапов и затем Streamlit.
# Вывод пайплайна и сервера идёт в текущий терминал без буферизации,
# поэтому прогресс виден в реальном времени.
#
# Примеры:
#   ./run_all.sh                     # весь пайплайн по config.yaml + дашборд
#   ./run_all.sh --from ner          # этапы начиная с NER + дашборд
#   ./run_all.sh --only validate     # только валидация + дашборд
#   ./run_all.sh --no-dashboard      # только пайплайн
#   ./run_all.sh --dashboard-only    # только дашборд, без пайплайна
#   ./run_all.sh --port 8502         # дашборд на другом порту
#   ./run_all.sh -- --dry-run        # аргументы после "--" уходят в run_pipeline.py
#
# Этап parse по умолчанию пропускается, если в config.yaml стоит
# pipeline.include_parse: false (база SQLite уже собрана).
#
# Требования:
#   - Python 3.12+;
#   - зависимости из requirements.txt — до запуска скрипт сверяет
#     их наличие и версии через проги/check_env.py --deps-only;
#   - Git Bash, WSL или Linux/macOS (на Windows удобнее Git Bash).
#
# Переменные окружения:
#   PYTHON              путь к интерпретатору (по умолчанию ищется .venv/python);
#   STREAMLIT_PORT      порт дашборда (по умолчанию 8501);
#   STREAMLIT_ADDRESS   адрес прослушивания (по умолчанию localhost).

set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PIPELINE_SCRIPT="$ROOT/проги/run_pipeline.py"
APP_SCRIPT="$ROOT/app.py"
CHECK_ENV="$ROOT/проги/check_env.py"

RUN_PIPELINE=1
RUN_DASHBOARD=1
PORT="${STREAMLIT_PORT:-8501}"
ADDRESS="${STREAMLIT_ADDRESS:-localhost}"
PIPELINE_ARGS=()

usage() {
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next }
         NR > 1 && !/^#/ { exit }' "${BASH_SOURCE[0]}"
}

die() {
    printf 'Ошибка: %s\n' "$*" >&2
    exit 1
}

while (($#)); do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --no-dashboard)
            RUN_DASHBOARD=0
            shift
            ;;
        --dashboard-only)
            RUN_PIPELINE=0
            shift
            ;;
        --port)
            (($# >= 2)) || die "после --port нужен номер порта"
            PORT="$2"
            shift 2
            ;;
        --address)
            (($# >= 2)) || die "после --address нужен адрес"
            ADDRESS="$2"
            shift 2
            ;;
        --)
            shift
            PIPELINE_ARGS+=("$@")
            break
            ;;
        *)
            # Неизвестные аргументы не теряем: это параметры run_pipeline.py
            # (--only, --from, --to, --force, --dry-run, --config и т. д.).
            PIPELINE_ARGS+=("$1")
            shift
            ;;
    esac
done

find_python() {
    if [[ -n "${PYTHON:-}" ]]; then
        printf '%s\n' "$PYTHON"
        return 0
    fi

    local candidate
    for candidate in \
        "$ROOT/.venv/Scripts/python.exe" \
        "$ROOT/venv/Scripts/python.exe" \
        "$ROOT/.venv/bin/python" \
        "$ROOT/venv/bin/python"
    do
        if [[ -x "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done

    if command -v python >/dev/null 2>&1; then
        command -v python
        return 0
    fi
    if command -v python3 >/dev/null 2>&1; then
        command -v python3
        return 0
    fi
    return 1
}

PYTHON_BIN="$(find_python)" || die "Python не найден. Установите Python 3.12+ или задайте PYTHON=/путь/к/python."

if ((!RUN_PIPELINE && !RUN_DASHBOARD)); then
    die "нечего запускать: одновременно указаны --dashboard-only и --no-dashboard"
fi

[[ -f "$PIPELINE_SCRIPT" ]] || die "не найден оркестратор: $PIPELINE_SCRIPT"
[[ -f "$CHECK_ENV" ]] || die "не найден скрипт проверки окружения: $CHECK_ENV"

# Сверяем установленные пакеты и их версии с requirements.txt.
if ! "$PYTHON_BIN" "$CHECK_ENV" --deps-only; then
    die "окружение не соответствует requirements.txt. Выполните: \"$PYTHON_BIN\" -m pip install -r requirements.txt"
fi

if ((RUN_DASHBOARD)); then
    [[ -f "$APP_SCRIPT" ]] || die "не найден дашборд: $APP_SCRIPT"
fi

# UTF-8 и небуферизованный вывод важны для кириллицы и «живого» лога.
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
export PYTHONUNBUFFERED=1

echo "Проект:  $ROOT"
echo "Python:  $PYTHON_BIN"
echo

if ((RUN_PIPELINE)); then
    echo "=== Этап 1/2: ML-пайплайн ==="
    if ((${#PIPELINE_ARGS[@]})); then
        "$PYTHON_BIN" "$PIPELINE_SCRIPT" "${PIPELINE_ARGS[@]}"
    else
        "$PYTHON_BIN" "$PIPELINE_SCRIPT"
    fi
    echo
fi

if ((RUN_DASHBOARD)); then
    echo "=== Этап 2/2: Streamlit ==="
    echo "Откройте http://${ADDRESS}:${PORT}"
    echo "Остановка: Ctrl+C"
    echo

    # exec заменяет текущий shell процессом Streamlit: Ctrl+C корректно
    # останавливает сервер, а его лог продолжает идти в этот терминал.
    exec "$PYTHON_BIN" -m streamlit run "$APP_SCRIPT" \
        --server.address "$ADDRESS" \
        --server.port "$PORT"
fi

if ((RUN_PIPELINE)); then
    echo "Готово: пайплайн завершён, дашборд не запускался (--no-dashboard)."
fi
