# NRP Tutorial

1. Log in to NRP at https://nrp.ai/
	- Following the instructions at https://nrp.ai/documentation/userdocs/start/getting-started/
    - Confirm you have access to the "ucsd-ubellur-ugcapstone-d38" namespace under `My account > Namespaces`. 
        - If you do not, contact your TA and Dr. Bellur to add you.
2. Install client tools and verify connection
	- Install kubectl, the kubectl-oidc_login (kubelogin) plugin, and the nrp config file on your computer.
    - Make sure to install the official NRP configuration from the getting started page above.
    - Verify 
		- `kubectl get nodes` provides a very long output
		- `kubectl get pods -n ucsd-ubellur-ugcapstone-d38` Will likely yield "No resources found," this means you have an active connection.
3. Request an interactive JupyterHub server
	- Access the kubernetes JupyterHub Resources at https://nrp.ai/documentation/userdocs/start/using-nautilus/
	- request the compute and memory appropriate for your work that day
	- Please review cluster policies at https://nrp.ai/documentation/userdocs/start/policies/
		+ Of note: Interactive pods (jupyterhub) is limited to 2 GPUs, 32 GB RAM, and 16 CPU cores
4. Non-interactive jobs for more compute 
	1. Create a job manifest file like: "job-example.yaml" below:
		```
		apiVersion: batch/v1
		kind: Job
		metadata:
		  name: training-job
		  namespace: ucsd-ubellur-ugcapstone-d38
		spec:
		  backoffLimit: 1
		  template:
		    spec:
		      containers:
		      - name: worker
		        image: nvcr.io/nvidia/pytorch:24.04-py3
		        command: ["python", "-c", "import torch; print(torch.cuda.device_count())"]
		        resources:
		          requests:
		            cpu: "8"
		            memory: "32Gi"
		            nvidia.com/gpu: "1"
		          limits:
		            cpu: "8"
		            memory: "32Gi"
		            nvidia.com/gpu: "1"
		        env:
		        - name: MY_VAR
		          value: "example"
		      restartPolicy: Never
		```
		- This job runs the command
			```
			python -c import torch; print(torch.cuda.device_count())
			```
		- The activity is defined by image, command / args. Example alternative: 
			```
			command: ["bash", "-c"]
			args: ["python /workspace/train.py"]
			```
	2. Submit the job 
	```
	kubectl apply -f job-example.yaml -n ucsd-ubellur-ugcapstone-d38
	```
	3. Monitor progress
		```
		kubectl get jobs -n ucsd-ubellur-ugcapstone-d38
		kubectl get pods -n ucsd-ubellur-ugcapstone-d38 -l job-name=<job-name>
		kubectl logs -f <pod-name> -n ucsd-ubellur-ugcapstone-d38
		```
	3. Collect outputs to your Domain's Persistent Volume if applicable, or use `kubectl cp` to bring files out of the completed pod.
		- To browse or copy what is on our volume `piquant-data`, start the small data shell in `k8s/data-shell.yaml`. It mounts the volume at `/data`, needs no GPU, and exits on its own after 6 hours:
			```
			kubectl apply -f k8s/data-shell.yaml
			kubectl -n ucsd-ubellur-ugcapstone-d38 exec -it data-shell -- sh
			kubectl -n ucsd-ubellur-ugcapstone-d38 cp data-shell:/data/results ./nrp-results
			kubectl -n ucsd-ubellur-ugcapstone-d38 delete pod data-shell
			```
	4. **Clean up**  
	`kubectl delete job <job-name> -n ucsd-ubellur-ugcapstone-d38`
	
5. Shutting down your resources cleanly 
	- (Do not leave an interactive tab open while laptop is asleep)
	1. From the **JupyterHub UI**
		 - Navigate to File > Hub Control Panel and click the "Stop My Server" button. This terminates the pod and releases GPUs/CPU/RAM.
	 2. For **Non-interactive pods**
		 - List the active pods `kubectl get pods -n ucsd-ubellur-ugcapstone-d38`
		 - Identify your pods (careful not to quit anyone else's)
		 - Use `kubectl delete pod <username> -n ucsd-ubellur-ugcapstone-d38` to release the compute resources
		 - Verify the pod is gone by using `kubectl get pods -n ucsd-ubellur-ugcapstone-d38` again

## Running our LIBERO evaluation job

`k8s/eval-libero.yaml` runs `scripts/nrp_eval.sh`, which evaluates one LIBERO suite with `scripts/eval_libero.sh` and copies the outputs to our volume `piquant-data`.

1. Once per namespace, create the volume and the Hugging Face token secret. The token needs access to the gated [`google/paligemma-3b-pt-224`](https://huggingface.co/google/paligemma-3b-pt-224) repo, whose tokenizer Pi0.5 loads. `read -s` keeps the token out of your shell history:
	```
	kubectl apply -f k8s/pvc.yaml
	read -s HF_TOKEN
	kubectl -n ucsd-ubellur-ugcapstone-d38 create secret generic hf-token --from-literal=token="$HF_TOKEN"
	```
2. Set `SUITE`, `EPISODES` and `GIT_REF` in `k8s/eval-libero.yaml`. The job passes `GIT_REF` to `git clone --branch`, which takes a branch or a tag but not a commit, so tag the commit a report run uses.
3. Start the job and follow its log. Delete any earlier job of the same name first:
	```
	kubectl apply -f k8s/eval-libero.yaml
	kubectl -n ucsd-ubellur-ugcapstone-d38 logs -f job/eval-libero
	```
4. The results land in `/data/results/<suite>-<UTC time>/` on the volume. Copy them out with the data shell from step 4 above, then delete the job:
	```
	kubectl -n ucsd-ubellur-ugcapstone-d38 delete job eval-libero
	```
