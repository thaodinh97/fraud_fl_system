from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
import boto3

app = FastAPI(title="Fraud Detection MLOps Control Plane")

# Cấu hình các biến hạ tầng (Lấy từ Terraform)
CLUSTER_NAME = "fraud-detection-fl-project-cluster"
TASK_DEFINITION = "fraud-detection-fl-project-client"
SUBNETS = ["subnet-02d462a0672db4f31"] # Thay subnet của bạn
SECURITY_GROUPS = ["sg-0c08ece8c624851d3"] # Thay SG của bạn

ecs_client = boto3.client('ecs', region_name='us-east-1')

# Định nghĩa cấu trúc dữ liệu nhận vào
class UnlearnRequest(BaseModel):
    client_id: int
    server_ip: str
    forget_ids: list[str]  # Ví dụ: ["Transaction_123", "Transaction_456"]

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
                    'subnets': SUBNETS,
                    'securityGroups': SECURITY_GROUPS,
                    'assignPublicIp': 'ENABLED'
                }
            },
            overrides={
                'containerOverrides': [
                    {
                        'name': 'client-container',
                        'command': [
                            "--cid", str(request.client_id),
                            "--server-address", f"{request.server_ip}:8080",
                            "--data-dir", "s3://dacn-fraud-detection-data/data",
                            "--forget-ids", forget_ids_str
                        ]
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
        
        # Nếu task đã dừng, kiểm tra xem nó thành công (ExitCode 0) hay lỗi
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
                
        # Các trạng thái đang chạy: PROVISIONING, PENDING, ACTIVATING, RUNNING
        return {
            "status": last_status,
            "message": f"Hệ thống đang xử lý. Trạng thái hiện tại: {last_status}"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))