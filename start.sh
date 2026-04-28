kubectl delete -f apply.yaml
kubectl apply -f apply.yaml
sleep 20
cd workload
python3 -u run_workload.py --nodenum 8 
cd ..
