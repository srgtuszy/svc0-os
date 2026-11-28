FROM docker.io/library/ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    bc \
    binutils \
    binutils-aarch64-linux-gnu \
    bison \
    ca-certificates \
    clang \
    cpio \
    curl \
    dosfstools \
    e2fsprogs \
    fdisk \
    file \
    flex \
    gcc \
    gcc-aarch64-linux-gnu \
    git \
    gzip \
    iproute2 \
    kmod \
    libelf-dev \
    libncurses-dev \
    libssl-dev \
    lld \
    llvm \
    make \
    mtools \
    musl-tools \
    openssh-client \
    pahole \
    python3 \
    qemu-system-arm \
    qemu-system-x86 \
    socat \
    squashfs-tools \
    tar \
    xz-utils \
    zstd \
    && rm -rf /var/lib/apt/lists/*

# Install `just` command runner (static musl binary)
RUN curl -fsSL https://github.com/casey/just/releases/download/1.36.0/just-1.36.0-x86_64-unknown-linux-musl.tar.gz \
    | tar -xz -C /usr/local/bin just \
    && chmod +x /usr/local/bin/just

WORKDIR /workspace
