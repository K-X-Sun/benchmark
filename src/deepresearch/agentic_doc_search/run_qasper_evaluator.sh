# Set directory variables
ROOT_DIR="../../../"
VENV_DIR="${ROOT_DIR}/.venv"
ASSETS_DIR="${ROOT_DIR}/assets"
OUTPUTS_DIR="${ROOT_DIR}/outputs"
MODEL_VERSION="predicted_answers_segmentation_results_qwen3-30b_v0.3"
SRC_DIR="${ROOT_DIR}/src"

# Run the command with nohup
nohup bash -c "source ${VENV_DIR}/bin/activate && export PYTHONPATH=${SRC_DIR}:\$PYTHONPATH && python qasper_evaluator.py \
    --max_workers 4 \
    --limit 9999 \
    --predictions ${OUTPUTS_DIR}/${MODEL_VERSION}.jsonl \
    --output ${OUTPUTS_DIR}/output_${MODEL_VERSION} \
    --use_llm " \
    > output_qasper_evaluator_${MODEL_VERSION}.log 2>&1 &
