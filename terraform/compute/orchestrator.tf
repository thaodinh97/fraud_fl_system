
resource "aws_security_group" "orchestrator_sg" {
  name        = "${var.project_name}-orchestrator-sg"
  description = "Cho phep truy cap API FastAPI"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"] 
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_iam_role" "orchestrator_task_role" {
  name = "${var.project_name}-orchestrator-task-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy" "orchestrator_ecs_policy" {
  name = "${var.project_name}-ecs-control-policy"
  role = aws_iam_role.orchestrator_task_role.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "ecs:RunTask",
          "ecs:DescribeTasks"
        ]
        Resource = "*"
      },
      {
        Effect = "Allow"
        Action = "iam:PassRole"
        Resource = [
          aws_iam_role.ecs_execution_role.arn,
          aws_iam_role.ecs_task_role.arn
        ]
      }
    ]
  })
}

resource "aws_ecs_task_definition" "orchestrator_task" {
  family                   = "${var.project_name}-orchestrator"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = "256" 
  memory                   = "512"
  execution_role_arn       = aws_iam_role.ecs_execution_role.arn
  task_role_arn            = aws_iam_role.orchestrator_task_role.arn 

  container_definitions = jsonencode([{
    name      = "orchestrator-container"
    image     = "911893329503.dkr.ecr.us-east-1.amazonaws.com/fraud-detection-fl-project-orchestrator:latest"
    essential = true
    portMappings = [{
      containerPort = 8000
      hostPort      = 8000
    }]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        "awslogs-group"         = aws_cloudwatch_log_group.fl_logs.name
        "awslogs-region"        = var.aws_region
        "awslogs-stream-prefix" = "orchestrator"
      }
    }
  }])
}

resource "aws_ecs_service" "orchestrator_service" {
  name            = "${var.project_name}-orchestrator-service"
  cluster         = aws_ecs_cluster.fl_cluster.id
  task_definition = aws_ecs_task_definition.orchestrator_task.arn
  desired_count   = 1

  capacity_provider_strategy {
    capacity_provider = "FARGATE_SPOT"
    weight            = 100
  }

  network_configuration {
    subnets          = data.aws_subnets.default.ids
    security_groups  = [aws_security_group.orchestrator_sg.id]
    assign_public_ip = true
  }
}