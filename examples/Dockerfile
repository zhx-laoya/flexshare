# Copyright 2020 Petuum, Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


FROM python:3.7-slim
WORKDIR /root

# FROM pytorch/pytorch:1.6.0-cuda10.1-cudnn7-runtime
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime
WORKDIR /root

# Install apps
COPY examples/requirements.txt .
COPY adaptdl adaptdl

RUN cd adaptdl && python3 setup.py bdist_wheel

RUN pip install packaging -i https://pypi.tuna.tsinghua.edu.cn/simple

ARG ADAPTDL_VERSION=0.1.0
RUN ADAPTDL_VERSION=${ADAPTDL_VERSION} pip install -i https://pypi.tuna.tsinghua.edu.cn/simple adaptdl/dist/*.whl
RUN pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt


RUN rm -rf adaptdl/dist

COPY examples examples

ENV PYTHONUNBUFFERED=true

