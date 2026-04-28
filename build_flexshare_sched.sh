docker build -t flexshare_sched -f sched/Dockerfile .
docker save flexshare_sched:latest > flexshare_sched.tar
crictl rmi flexshare_sched
ctr -n k8s.io images import flexshare_sched.tar 
