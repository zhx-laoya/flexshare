# FlexShare Scheduler Dockerfile

FROM python:3.8
WORKDIR /root/flexshare

COPY adaptdl adaptdl
COPY sched sched
# COPY cli/bin/adaptdl cli/bin/adaptdl

RUN cd adaptdl && python3 setup.py bdist_wheel
RUN cd sched && python3 setup.py bdist_wheel
ARG ADAPTDL_VERSION=0.0.0
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
RUN ADAPTDL_VERSION=${ADAPTDL_VERSION} pip install adaptdl/dist/*.whl
RUN pip install sched/dist/*.whl
# requirements

WORKDIR /root
RUN rm -rf adaptdl/dist
RUN rm -rf sched/dist

CMD ["python", "-m", "flexshare.sched.main"]
