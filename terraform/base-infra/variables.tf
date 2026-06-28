variable "aws_region" {
  description = "AZ to deploy AWS"
  type        = string
  default     = "us-east-1"
}

variable "project_name" {
  description = "Project name"
  type        = string
  default     = "fraud-detection-fl-project"
}

variable "environment" {
  description = "Environment"
  type        = string
  default     = "dev"
}

variable "bucket_name" {
  description = "Bucket name"
  type        = string
  default     = "dacn-fraud-detection-data"
}