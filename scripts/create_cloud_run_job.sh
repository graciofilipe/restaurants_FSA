#!/bin/bash
# Helper script to create/update the Cloud Run Job for Weekly Fetch
# Usage: ./scripts/create_cloud_run_job.sh [IMAGE_URL]

IMAGE_URL=${1:-"europe-west2-docker.pkg.dev/${GOOGLE_CLOUD_PROJECT}/cloud-run-source-deploy/restaurants-fsa:latest"}
REGION="europe-west2"
JOB_NAME="fetch-weekly"

echo "Creating/Updating Cloud Run Job: $JOB_NAME using image: $IMAGE_URL"

gcloud run jobs create $JOB_NAME \
    --image $IMAGE_URL \
    --command "python" \
    --args="-m","app.cron.fetch_weekly" \
    --region $REGION \
    --memory 1Gi \
    --task-timeout 3600s \
    --set-env-vars GOOGLE_CLOUD_PROJECT=$GOOGLE_CLOUD_PROJECT \
    || gcloud run jobs update $JOB_NAME \
        --image $IMAGE_URL \
        --command "python" \
        --args="-m","app.cron.fetch_weekly" \
        --region $REGION \
        --memory 1Gi \
        --set-env-vars GOOGLE_CLOUD_PROJECT=$GOOGLE_CLOUD_PROJECT
