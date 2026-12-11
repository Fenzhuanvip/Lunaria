# HarmonyOS HAP 构建沙箱基础镜像
# 在 GitHub Actions 中用 kaniko 构建（无需 Docker 守护进程）
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Shanghai

# 基础工具链
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    ca-certificates \
    curl \
    wget \
    git \
    unzip \
    zip \
    python3 \
    python3-pip \
    nodejs \
    npm \
    clang \
    lld \
    llvm \
    build-essential \
    cmake \
    ninja-build \
    pkg-config \
    libpython3-dev \
    && rm -rf /var/lib/apt/lists/*

# HarmonyOS 命令行工具（SDK + hvigor + ohpm）
# 用法：构建时通过 --build-arg HARMONYOS_TOOLS_URL=<url> 传入 DevEco command-line-tools 压缩包
ARG HARMONYOS_TOOLS_URL=""
RUN if [ -n "$HARMONYOS_TOOLS_URL" ]; then \
      mkdir -p /opt/harmonyos && \
      curl -fsSL "$HARMONYOS_TOOLS_URL" -o /tmp/tools.zip && \
      unzip -q /tmp/tools.zip -d /opt/harmonyos && \
      rm -f /tmp/tools.zip && \
      ln -s /opt/harmonyos/command-line-tools/bin/* /usr/local/bin/ 2>/dev/null || true; \
    fi

# 数据任务栈：akshare(A股) / yfinance(美股港股) / pandas
# 构建纯构建镜像时传 --build-arg INSTALL_DATA_STACK=false 跳过
ARG INSTALL_DATA_STACK=true
RUN if [ "$INSTALL_DATA_STACK" = "true" ]; then \
      pip3 install --no-cache-dir --upgrade pip && \
      pip3 install --no-cache-dir akshare yfinance pandas; \
    fi

# 工作目录
WORKDIR /workspace

CMD ["/bin/bash"]