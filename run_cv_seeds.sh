#!/usr/bin/env bash
#
# 串行运行某个划分策略下的 5 折交叉验证，种子可指定。
#
# 用法：
#   bash run_cv_seeds.sh [SPLIT] [GPU] [SEED ...]
#
#   SPLIT   划分策略，取 random / sequence / smiles；默认 sequence
#   GPU     物理卡号，传给 train.py 的 --gpu。写 "-" 或省略则用 train.py 默认值（0）
#   SEED    一个或多个随机种子；省略则为 1 2 3 4 5
#
# 常见用法（推荐：一个划分一张卡，同时提交，互不干扰）
#
#   nohup bash run_cv_seeds.sh smiles 0 > logs/poolfix/run_smiles.out 2>&1 &
#   nohup bash run_cv_seeds.sh random 1 > logs/poolfix/run_random.out 2>&1 &
#
#   # 只补跑某几个 seed
#   bash run_cv_seeds.sh sequence 2 3 4
#
#   # 只看会执行什么命令，不真跑（提交前自检）
#   CV_DRY_RUN=1 bash run_cv_seeds.sh smiles 0
#
# 日志：logs/poolfix/<SPLIT>_cv_seed<k>.log
# 产物：runs_poolfix/<SPLIT>_cv_seed<k>_<timestamp>/
#
# 注意：输出目录用 runs_poolfix/ 而不是 runs/，因为 runs/ 里是 padding 池化 bug
# 修复前训练的旧 checkpoint。两者混在一个目录会让后续注意力抽取工具
# （按 <runs_root>/<split>_cv_seed* 发现 run）同时命中新旧两套，务必分开。
# 同一目录下三种划分靠 <split>_ 前缀区分，注意力工具用 --split 过滤，不会串。
# 除 pooling 修复本身外，所有超参保持默认，保证新旧结果可比。
#
# 环境变量：
#   CV_DRY_RUN=1       只打印命令不执行
#   CV_THREADS=8       OMP/MKL 线程数（单进程实测 CPU≈墙钟，限线程只为并行时避免超订）
#   CV_IDX_DIR=<dir>   走 idx 划分时的目录（含 split0*.csv）
#   CV_IDX_PREFIX=<p>  idx 划分的文件前缀，默认 split
#   CV_RUN_PREFIX=<p>  run_name 前缀，默认等于 SPLIT（消融实验用它避免撞注意力工具的 glob）
#   CV_EXTRA_ARGS=".." 透传给 train.py 的额外参数，例如 "--cross_attn_layers 0"
#
# 示例（今晚的四条）：
#   CV_IDX_DIR=splits/seqsim_t07_seed1 CV_RUN_PREFIX=seqsim_t70 \
#       bash run_cv_seeds.sh idx 0 1 2 3
#   CV_EXTRA_ARGS="--cross_attn_layers 0" CV_RUN_PREFIX=abl_nocross \
#       bash run_cv_seeds.sh sequence 2 1 2 3
#
# 注意：注意力层数为 0 的 run（如 abl_nocross）不要拿去抽注意力，抽取工具会拿到空权重。

set -u
set -o pipefail

cd "$(dirname "$0")" || exit 1

# ------------------------------- 参数解析 -------------------------------
SPLIT="${1:-sequence}"
GPU_ARG="${2:--}"

if [ "$#" -ge 3 ]; then
    shift 2
    SEEDS=("$@")
else
    SEEDS=(1 2 3 4 5)
fi

case "$SPLIT" in
    random|sequence|smiles) ;;
    idx)
        if [ -z "${CV_IDX_DIR:-}" ]; then
            echo "ERROR: idx 划分需要 CV_IDX_DIR=<目录>（含 split0*.csv）" >&2
            exit 2
        fi
        if [ ! -d "$CV_IDX_DIR" ]; then
            echo "ERROR: CV_IDX_DIR 不存在：$CV_IDX_DIR" >&2
            exit 2
        fi
        ;;
    *)
        echo "ERROR: 未知划分 '$SPLIT'（train.py 只接受 random / sequence / smiles / idx）" >&2
        echo "用法: bash run_cv_seeds.sh [SPLIT] [GPU] [SEED ...]" >&2
        exit 2
        ;;
esac

RUN_PREFIX="${CV_RUN_PREFIX:-$SPLIT}"
extra=()
if [ -n "${CV_EXTRA_ARGS:-}" ]; then
    # 故意不做引号解析：参数里不含空格值，按空白拆分即可
    read -r -a extra <<< "$CV_EXTRA_ARGS"
fi

if [ "$GPU_ARG" = "-" ] || [ -z "$GPU_ARG" ]; then
    GPU_ARGS=()
    GPU_DESC="train.py 默认（0）"
else
    case "$GPU_ARG" in
        *[!0-9]*)
            echo "ERROR: GPU 必须是整数或 '-'，收到 '$GPU_ARG'" >&2
            exit 2
            ;;
    esac
    GPU_ARGS=(--gpu "$GPU_ARG")
    GPU_DESC="$GPU_ARG"
fi

OUTPUT_DIR=runs_poolfix
LOG_DIR=logs/poolfix
THREADS="${CV_THREADS:-8}"

# 限制 BLAS/OMP 线程：单进程训练实测 CPU 时间≈墙钟时间（注意力 kernel 碎、并行度低），
# 限线程不会拖慢它，但能避免两个训练进程互相超订。
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"

mkdir -p "$LOG_DIR" "$OUTPUT_DIR"

# ---------------------- 环境自检（base 环境没有 torch） ----------------------
# 优先使用 $ENV_PYTHON（可外部指定）；否则回退到 conda pytorch 环境的常见位置，
# 再回退到 PATH 里的 python。
ENV_PYTHON="${ENV_PYTHON:-$HOME/miniconda3/envs/pytorch/bin/python}"
if [ -x "$ENV_PYTHON" ] && "$ENV_PYTHON" -c "import torch" >/dev/null 2>&1; then
    PYTHON_BIN="$ENV_PYTHON"
elif python -c "import torch" >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
else
    echo "ERROR: 找不到能 import torch 的 python。" >&2
    echo "       尝试过: $ENV_PYTHON" >&2
    echo "       请先执行: conda activate pytorch" >&2
    exit 2
fi
echo "python: $PYTHON_BIN"

# ---------------------------- GPU 预检（仅提示） ----------------------------
if [ ${#GPU_ARGS[@]} -gt 0 ] && command -v nvidia-smi >/dev/null 2>&1; then
    GPU_LINE="$(nvidia-smi -i "$GPU_ARG" --query-gpu=memory.used,memory.total,utilization.gpu \
        --format=csv,noheader 2>/dev/null | head -1)"
    [ -n "$GPU_LINE" ] && echo "GPU $GPU_ARG 当前：$GPU_LINE"
fi

# ------------------------------ 开始运行 ------------------------------
echo "=============================================="
echo "Serial 5-fold CV, split=${SPLIT}, seeds: ${SEEDS[*]}"
echo "  run_name 前缀 : ${RUN_PREFIX}_cv_seed<k>"
[ "$SPLIT" = "idx" ] && echo "  idx 目录      : ${CV_IDX_DIR} (prefix=${CV_IDX_PREFIX:-split})"
[ ${#extra[@]} -gt 0 ] && echo "  额外参数      : ${extra[*]}"
echo "  输出目录      : ${OUTPUT_DIR}/"
echo "  日志目录      : ${LOG_DIR}/"
echo "  GPU           : ${GPU_DESC}"
echo "  OMP threads   : ${THREADS}"
[ -n "${CV_DRY_RUN:-}" ] && echo "  *** DRY RUN：只打印命令，不执行 ***"
echo "Started at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="

FAILED=()
SKIPPED=()

for seed in "${SEEDS[@]}"; do
    run_name="${RUN_PREFIX}_cv_seed${seed}"
    log_file="${LOG_DIR}/${run_name}.log"

    existing="$(ls -d "${OUTPUT_DIR}/${run_name}"_* 2>/dev/null | tail -1 || true)"
    if [ -n "$existing" ]; then
        echo "[note] 已存在同名 run：${existing}（本次会另建带新时间戳的目录）"
    fi

    cmd=("$PYTHON_BIN" train.py
        --cross_validation
        --n_splits 5
        --split_strategy "$SPLIT"
        --seed "$seed"
        --output_dir "$OUTPUT_DIR"
        --run_name "$run_name"
    )
    if [ "$SPLIT" = "idx" ]; then
        cmd+=(--idx_split_dir "$CV_IDX_DIR" --idx_split_prefix "${CV_IDX_PREFIX:-split}")
    fi
    [ ${#extra[@]} -gt 0 ] && cmd+=("${extra[@]}")
    [ ${#GPU_ARGS[@]} -gt 0 ] && cmd+=("${GPU_ARGS[@]}")

    echo ""
    echo "----------------------------------------------"
    echo "[$(date '+%H:%M:%S')] Starting seed ${seed} -> ${run_name}"
    echo "  log: ${log_file}"
    echo "----------------------------------------------"

    if [ -n "${CV_DRY_RUN:-}" ]; then
        printf '  cmd:'; printf ' %q' "${cmd[@]}"; echo
        SKIPPED+=("$seed")
        continue
    fi

    t0=$(date +%s)
    "${cmd[@]}" > "$log_file" 2>&1
    status=$?
    mins=$(( ($(date +%s) - t0) / 60 ))

    if [ $status -eq 0 ]; then
        echo "[$(date '+%H:%M:%S')] Finished seed ${seed} OK (${mins} min)"
    else
        echo "[$(date '+%H:%M:%S')] FAILED seed ${seed} (exit ${status}, ${mins} min)"
        echo "  see ${log_file}"
        echo "  --- ${log_file} 末尾 15 行 ---"
        tail -15 "$log_file"
        FAILED+=("$seed")
    fi
done

echo ""
echo "=============================================="
echo "All seeds done at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Results: ${OUTPUT_DIR}/"
if [ ${#SKIPPED[@]} -gt 0 ] && [ ${#FAILED[@]} -eq 0 ]; then
    echo "DRY RUN: 未执行训练（seeds ${SKIPPED[*]} 已列出）"
    exit 0
fi
if [ ${#FAILED[@]} -eq 0 ]; then
    echo "Result: all seeds succeeded"
else
    echo "Result: ${#FAILED[@]} seed(s) failed -> ${FAILED[*]}"
    echo "重跑失败的 seed： CV_RUN_PREFIX=${RUN_PREFIX} bash run_cv_seeds.sh ${SPLIT} ${GPU_ARG} ${FAILED[*]}"
fi
echo "=============================================="

exit $([ ${#FAILED[@]} -eq 0 ] && echo 0 || echo 1)
