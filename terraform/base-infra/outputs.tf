output "s3_bucket_name" {
  value = aws_s3_bucket.ml_data_bucket.bucket
}

output "ecr_server_repository_url" {
  value = aws_ecr_repository.flower_server_repo.repository_url
}

output "ecr_client_repository_url" {
  value = aws_ecr_repository.flower_client_repo.repository_url
}