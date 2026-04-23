# Set directory variables
ROOT_DIR="../../../"
VENV_DIR="${ROOT_DIR}/.venv"
ASSETS_DIR="${ROOT_DIR}/assets"
OUTPUTS_DIR="${ROOT_DIR}/outputs"
MODEL_VERSION="segmentation_results_qwen3-30b_v0.3"
SRC_DIR="${ROOT_DIR}/src"

# Run the command with nohup
nohup bash -c "source ${VENV_DIR}/bin/activate && export PYTHONPATH=${SRC_DIR}:\$PYTHONPATH && python rag_qa.py --num_workers 10 --limit 9999 \
    --chunk_documents_folder ${ASSETS_DIR}/qasper_data/segments/${MODEL_VERSION} \
    --output ${OUTPUTS_DIR}/output_${MODEL_VERSION} \
    --persist_directory ${ASSETS_DIR}/chroma_db/output_${MODEL_VERSION} \
    --ref_predicted_answer_file ${OUTPUTS_DIR}/predicted_answers_agentic.jsonl" \
    > output_qa_rag_${MODEL_VERSION}.log 2>&1 &
