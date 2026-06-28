data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}

data "terraform_remote_state" "base_infra" {
  backend = "local"
  config = {
    path = "../base-infra/terraform.tfstate"
  }
}

resource "aws_security_group" "fl_sg" {
  name        = "${var.project_name}-sg"
  description = "Allow gRPC communication in Flower Server"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    from_port   = 8080
    to_port     = 8080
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

resource "aws_iam_role" "ecs_execution_role" {
  name = "${var.project_name}-execution-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "ecs_execution_role_policy" {
  role       = aws_iam_role.ecs_execution_role.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

resource "aws_iam_role" "ecs_task_role" {
  name = "${var.project_name}-task-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy" "s3_access_policy" {
  name = "${var.project_name}-s3-access"
  role = aws_iam_role.ecs_task_role.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = ["s3:GetObject", "s3:PutObject", "s3:ListBucket"]
      Resource = [
        "arn:aws:s3:::${data.terraform_remote_state.base_infra.outputs.s3_bucket_name}",
        "arn:aws:s3:::${data.terraform_remote_state.base_infra.outputs.s3_bucket_name}/*"
      ]
    }]
  })
}

resource "aws_ecs_cluster" "fl_cluster" {
  name = "${var.project_name}-cluster"
}

resource "aws_ecs_cluster_capacity_providers" "fl_cluster_providers" {
  cluster_name       = aws_ecs_cluster.fl_cluster.name
  capacity_providers = ["FARGATE_SPOT", "FARGATE"]
}

resource "aws_cloudwatch_log_group" "fl_logs" {
  name              = "/ecs/${var.project_name}"
  retention_in_days = 7
}

resource "aws_ecs_task_definition" "server_task" {
  family                   = "${var.project_name}-server"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = "512"
  memory                   = "1024"
  execution_role_arn       = aws_iam_role.ecs_execution_role.arn
  task_role_arn            = aws_iam_role.ecs_task_role.arn

  container_definitions = jsonencode([{
    name      = "server-container"
    image     = "${data.terraform_remote_state.base_infra.outputs.ecr_server_repository_url}:latest"
    essential = true
    command   = ["--address", "0.0.0.0:8080", "--clients", "2", "--rounds", "5"]

    portMappings = [{
      containerPort = 8080
      hostPort      = 8080
    }]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        "awslogs-group"         = aws_cloudwatch_log_group.fl_logs.name
        "awslogs-region"        = var.aws_region
        "awslogs-stream-prefix" = "server"
      }
    }
  }])
}

resource "aws_ecs_task_definition" "client_task" {
  family                   = "${var.project_name}-client"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = "1024"
  memory                   = "2048"
  execution_role_arn       = aws_iam_role.ecs_execution_role.arn
  task_role_arn            = aws_iam_role.ecs_task_role.arn

  container_definitions = jsonencode([{
    name      = "client-container"
    image     = "${data.terraform_remote_state.base_infra.outputs.ecr_client_repository_url}:latest"
    essential = true
    # Chú ý: IP của Server sẽ được truyền vào lúc Run Task
    command = ["--cid", "0", "--server-address", "REPLACE_ME_LATER", "--data-dir", "s3://${data.terraform_remote_state.base_infra.outputs.s3_bucket_name}/data"]

    logConfiguration = {
      logDriver = "awslogs"
      options = {
        "awslogs-group"         = aws_cloudwatch_log_group.fl_logs.name
        "awslogs-region"        = var.aws_region
        "awslogs-stream-prefix" = "client"
      }
    }
  }])
}

resource "aws_ecs_service" "server_sevice" {
  name            = "${var.project_name}-server-service"
  cluster         = aws_ecs_cluster.fl_cluster.id
  task_definition = aws_ecs_task_definition.server_task.arn
  desired_count   = 1

  capacity_provider_strategy {
    capacity_provider = "FARGATE_SPOT"
    weight            = 100
  }

  network_configuration {
    subnets          = data.aws_subnets.default.ids
    security_groups  = [aws_security_group.fl_sg.id]
    assign_public_ip = true
  }
}