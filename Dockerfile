# Updated to Ubuntu 20.04 (GLIBC 2.31) — required for VS Code Server >= 1.86
# Ubuntu 18.04 (GLIBC 2.27) is incompatible with modern VS Code Remote-Containers.
FROM ubuntu:20.04

ARG DEBIAN_FRONTEND=noninteractive

# system
RUN echo "Installing base apt packages..." \
	&& export DEBIAN_FRONTEND=noninteractive \
	&& apt-get -y update --no-install-recommends \
	&& apt-get -y install --no-install-recommends \
	git \
	wget \
    libeigen3-dev \
    freeglut3-dev \
	sudo \
	&& apt-get autoremove -y \
	&& apt-get clean -y \
	&& rm -rf /var/lib/apt/lists/*

RUN DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC apt-get -y install tzdata 2>/dev/null || \
    (apt-get update && DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC apt-get -y install --no-install-recommends tzdata)

# Install build dependencies
# NOTE: gcc-6/g++-6 are NOT available on Ubuntu 20.04; gcc-9 (default) is used instead.
RUN echo "Installing build apt packages..." \
    && export DEBIAN_FRONTEND=noninteractive \
    && apt-get -y update --no-install-recommends \
    && apt-get -y install --no-install-recommends \
    cmake \
    libeigen3-dev \
    libopencv-dev \
    qtbase5-dev \
    libqt5opengl5-dev \
    qt5-default \
    gcc \
    g++ \
    build-essential \
    libboost-all-dev \
    libomp-dev \
    ca-certificates \
    && apt-get autoremove -y \
    && apt-get clean -y \
    && rm -rf /var/lib/apt/lists/*

# Install GUI and locale packages
RUN echo "Installing GUI and locale packages..." \
    && export DEBIAN_FRONTEND=noninteractive \
    && apt-get -y update --no-install-recommends \
    && apt-get -y install --no-install-recommends \
    language-pack-en-base \
    libcanberra-gtk-module \
    libcanberra-gtk3-module \
    locales \
    && apt-get autoremove -y \
    && apt-get clean -y \
    && rm -rf /var/lib/apt/lists/*

RUN locale-gen en_US.UTF-8 && \
    update-locale LANG=en_US.UTF-8
