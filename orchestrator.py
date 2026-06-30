from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
import boto3

app = FastAPI(title="Fraud Detection MLOps Control Plane")

# Cấu hình các biến hạ tầng (Lấy từ Terraform)
CLUSTER_NAME = "fraud-detection-fl-project-cluster"
TASK_DEFINITION = "fraud-detection-fl-project-client"
SUBNETS = ["subnet-045784f13bc909178"] 
SECURITY_GROUPS = ["sg-09b753cd080d68a2a"] 

ecs_client = boto3.client('ecs', region_name='us-east-1')

class UnlearnRequest(BaseModel):
    client_id: int
    server_ip: str
    subnet_id: list[str] = SUBNETS
    sg_id: list[str] = SECURITY_GROUPS
    forget_ids: list[str]
    unlearning_mode: str = "flower_sisa"
    sisa_registry_uri: str | None = None
    sisa_output_registry_uri: str | None = None


def _build_client_command(request: UnlearnRequest, forget_ids_str: str) -> list[str]:
    command = [
        "--cid", str(request.client_id),
        "--server-address", f"{request.server_ip}:8080",
        "--data-dir", "s3://dacn-fraud-detection-data/data",
        "--forget-ids", forget_ids_str,
        "--unlearning-mode", request.unlearning_mode,
    ]
    if request.unlearning_mode == "exact_sisa":
        if not request.sisa_registry_uri or not request.sisa_output_registry_uri:
            raise HTTPException(
                status_code=400,
                detail="exact_sisa requires sisa_registry_uri and sisa_output_registry_uri",
            )
        command.extend([
            "--sisa-registry-uri", request.sisa_registry_uri,
            "--sisa-output-registry-uri", request.sisa_output_registry_uri,
        ])
    return command

@app.post("/api/v1/unlearn")
def trigger_client_unlearning(request: UnlearnRequest):
    forget_ids_str = ",".join(request.forget_ids)
    
    try:
        response = ecs_client.run_task(
            cluster=CLUSTER_NAME,
            taskDefinition=TASK_DEFINITION,
            launchType='FARGATE',
            networkConfiguration={
                'awsvpcConfiguration': {
                    'subnets': request.subnet_id,
                    'securityGroups': request.sg_id,
                    'assignPublicIp': 'ENABLED'
                }
            },
            overrides={
                'containerOverrides': [
                    {
                        'name': 'client-container',
                        'command': _build_client_command(request, forget_ids_str)
                    }
                ]
            }
        )
        
        task_arn = response['tasks'][0]['taskArn']
        return {
            "status": "success", 
            "message": f"Đã kích hoạt Task Unlearning cho Client {request.client_id}",
            "task_arn": task_arn
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/unlearn/status")
def check_unlearn_status(task_arn: str = Query(..., description="Mã ARN của Task ECS trả về từ API unlearn")):
    """
    Theo dõi trạng thái của tiến trình Unlearning trên AWS Fargate
    """
    try:
        response = ecs_client.describe_tasks(
            cluster=CLUSTER_NAME,
            tasks=[task_arn]
        )
        
        if not response['tasks']:
            raise HTTPException(status_code=404, detail="Không tìm thấy Task. Có thể Task đã bị xóa hoặc ARN sai.")
            
        task = response['tasks'][0]
        last_status = task['lastStatus']
        
        if last_status == 'STOPPED':
            stop_code = task.get('stopCode', 'UNKNOWN')
            containers = task.get('containers', [])
            exit_code = containers[0].get('exitCode') if containers else None
            
            if exit_code == 0:
                return {
                    "status": "COMPLETED",
                    "message": "Quá trình Unlearning và Retrain đã hoàn tất thành công!",
                    "exit_code": exit_code
                }
            else:
                reason = containers[0].get('reason', task.get('stoppedReason', 'Lỗi không xác định'))
                return {
                    "status": "FAILED",
                    "message": f"Task thất bại. Lý do: {reason}",
                    "exit_code": exit_code
                }
                
        return {
            "status": last_status,
            "message": f"Hệ thống đang xử lý. Trạng thái hiện tại: {last_status}"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))