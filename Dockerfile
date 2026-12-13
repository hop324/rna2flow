FROM python:3.11-slim

WORKDIR /app

RUN python -m pip install --no-cache-dir \
    torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124

COPY pyproject.toml README.md ./
COPY src/ src/
RUN python -m pip install --no-cache-dir -e ".[dev,prep,topology]" \
    && python -m pip check \
    && python -c "import torch; assert torch.version.cuda == '12.4', torch.version.cuda"

COPY configs/ configs/
COPY scripts/ scripts/
COPY tests/ tests/
COPY notebooks/ notebooks/

CMD ["bash"]
