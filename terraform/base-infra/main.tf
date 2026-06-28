resource "aws_s3_bucket" "ml_data_bucket" {
  bucket = var.bucket_name
}

resource "aws_s3_bucket_versioning" "ml_data_bucket_versioning" {
  bucket = aws_s3_bucket.ml_data_bucket.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_ecr_repository" "flower_server_repo" {
  name                 = "${var.project_name}-server"
  image_tag_mutability = "MUTABLE"
  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_repository" "flower_client_repo" {
  name                 = "${var.project_name}-client"
  image_tag_mutability = "MUTABLE"
  image_scanning_configuration {
    scan_on_push = true
  }
}