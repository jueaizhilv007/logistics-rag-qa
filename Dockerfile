FROM python:3.11-slim

# 用官方静态编译的 uv 替代 pip：能直接吃 uv.lock，装出来的依赖和本地完全一致
COPY --from=ghcr.io/astral-sh/uv:0.12.17 /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# 先只拷依赖清单：只要 lock 没变，这一层就命中缓存，改代码不必重装依赖
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra api --no-install-project

# 再拷源码。uv sync 默认以 editable 方式装本项目，
# 所以 __file__ 仍指向 /app/src，rag_api 里 parents[2] 算出的项目根就是 /app
COPY src ./src
COPY config.yaml ./
COPY web ./web
RUN uv sync --frozen --no-dev --extra api

# 数据（LanceDB 索引、原始文档）不打进镜像，运行时挂卷；
# 索引是构建产物，不该和镜像版本绑死，换索引不该重打镜像
VOLUME ["/app/data"]

# 非 root 运行
RUN useradd --create-home --uid 10001 app && chown -R app:app /app
USER app

EXPOSE 8000

# 项目没有 /health，用只读的 /api/meta 探活
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/meta', timeout=2).status==200 else 1)"

CMD ["uvicorn", "rag_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
