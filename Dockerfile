FROM ros:noetic-perception

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    cmake \
    build-essential \
    libeigen3-dev \
    libpcl-dev \
    libfmt-dev \
    ros-noetic-eigen-conversions \
    ros-noetic-pcl-ros \
    ros-noetic-tf \
    ros-noetic-rviz \
    && rm -rf /var/lib/apt/lists/*

# Build and install Livox-SDK
RUN git clone --depth 1 https://github.com/Livox-SDK/Livox-SDK.git /tmp/Livox-SDK \
    && cd /tmp/Livox-SDK/build \
    && cmake .. \
    && make -j"$(nproc)" \
    && make install \
    && rm -rf /tmp/Livox-SDK

# Set up catkin workspace with livox_ros_driver and D-LI-Init
WORKDIR /root/catkin_ws
RUN mkdir -p src \
    && git clone --depth 1 https://github.com/Livox-SDK/livox_ros_driver.git src/livox_ros_driver

COPY . src/D-LI-Init

RUN source /opt/ros/noetic/setup.bash \
    && catkin_make -j"$(nproc)" \
    && echo "source /root/catkin_ws/devel/setup.bash" >> /root/.bashrc

CMD ["bash"]
