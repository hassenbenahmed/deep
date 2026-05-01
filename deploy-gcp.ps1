# ============================================================
# GCP Deployment Script (PowerShell)
# Builds, pushes, and deploys to Google Kubernetes Engine
#
# Usage:
#   .\deploy-gcp.ps1 -ProjectId "your-gcp-project-id"
#   .\deploy-gcp.ps1 -ProjectId "your-id" -ClusterName "my-cluster" -Region "us-central1"
# ============================================================

param(
    [Parameter(Mandatory=$true)]
    [string]$ProjectId,

    [string]$ClusterName = "brain-met-cluster",
    [string]$Zone = "us-central1-a",
    [int]$NumNodes = 3,
    [string]$MachineType = "e2-standard-4",
    [string]$Tag = "latest"
)

$ErrorActionPreference = "Stop"

# ── Color helpers ──
function Write-Step { param([string]$msg) Write-Host "`n===> $msg" -ForegroundColor Cyan }
function Write-Ok   { param([string]$msg) Write-Host "  [OK] $msg" -ForegroundColor Green }
function Write-Warn { param([string]$msg) Write-Host "  [WARN] $msg" -ForegroundColor Yellow }

$BACKEND_IMAGE  = "gcr.io/$ProjectId/brain-met-backend:$Tag"
$FRONTEND_IMAGE = "gcr.io/$ProjectId/brain-met-frontend:$Tag"

# ──────────────────────────────────────────────────────────────
# STEP 0: Prerequisites check
# ──────────────────────────────────────────────────────────────
Write-Step "Checking prerequisites..."

if (-not (Get-Command gcloud -ErrorAction SilentlyContinue)) {
    throw "Google Cloud SDK (gcloud) is not installed. Download from: https://cloud.google.com/sdk/docs/install"
}
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "Docker is not installed."
}
if (-not (Get-Command kubectl -ErrorAction SilentlyContinue)) {
    Write-Warn "kubectl not found. Installing via gcloud..."
    gcloud components install kubectl --quiet
}
Write-Ok "All prerequisites found"

# ──────────────────────────────────────────────────────────────
# STEP 1: Configure GCP project
# ──────────────────────────────────────────────────────────────
Write-Step "Configuring GCP project: $ProjectId"

gcloud config set project $ProjectId
gcloud config set compute/zone $Zone
Write-Ok "Project configured"

# ──────────────────────────────────────────────────────────────
# STEP 2: Enable required APIs
# ──────────────────────────────────────────────────────────────
Write-Step "Enabling required GCP APIs..."

$apis = @(
    "container.googleapis.com",
    "containerregistry.googleapis.com",
    "cloudbuild.googleapis.com",
    "monitoring.googleapis.com",
    "logging.googleapis.com"
)
foreach ($api in $apis) {
    gcloud services enable $api --quiet
    Write-Ok "Enabled $api"
}

# ──────────────────────────────────────────────────────────────
# STEP 3: Configure Docker for GCR authentication
# ──────────────────────────────────────────────────────────────
Write-Step "Authenticating Docker with GCR..."

gcloud auth configure-docker --quiet
Write-Ok "Docker authenticated with gcr.io"

# ──────────────────────────────────────────────────────────────
# STEP 4: Build and push Docker images
# ──────────────────────────────────────────────────────────────
Write-Step "Building backend image: $BACKEND_IMAGE"
docker build -f backend/Dockerfile.prod -t $BACKEND_IMAGE .
Write-Ok "Backend image built"

Write-Step "Building frontend image: $FRONTEND_IMAGE"
docker build -f frontend/Dockerfile.prod -t $FRONTEND_IMAGE .
Write-Ok "Frontend image built"

Write-Step "Pushing images to GCR..."
docker push $BACKEND_IMAGE
Write-Ok "Backend image pushed"
docker push $FRONTEND_IMAGE
Write-Ok "Frontend image pushed"

# ──────────────────────────────────────────────────────────────
# STEP 5: Create GKE cluster (if it doesn't exist)
# ──────────────────────────────────────────────────────────────
Write-Step "Checking GKE cluster: $ClusterName"

$existingCluster = gcloud container clusters list --filter="name=$ClusterName" --format="value(name)" 2>$null
if ($existingCluster -eq $ClusterName) {
    Write-Warn "Cluster '$ClusterName' already exists, skipping creation"
} else {
    Write-Step "Creating GKE cluster: $ClusterName ($NumNodes nodes, $MachineType)"
    gcloud container clusters create $ClusterName `
        --num-nodes=$NumNodes `
        --machine-type=$MachineType `
        --zone=$Zone `
        --enable-autorepair `
        --enable-autoupgrade `
        --enable-autoscaling --min-nodes=1 --max-nodes=5 `
        --quiet
    Write-Ok "Cluster created"
}

# ──────────────────────────────────────────────────────────────
# STEP 6: Connect to cluster
# ──────────────────────────────────────────────────────────────
Write-Step "Connecting to GKE cluster..."

gcloud container clusters get-credentials $ClusterName --zone=$Zone
Write-Ok "kubectl connected to $ClusterName"

# ──────────────────────────────────────────────────────────────
# STEP 7: Update K8s manifests with actual project ID
# ──────────────────────────────────────────────────────────────
Write-Step "Updating Kubernetes manifests with project ID..."

$k8sDir = "k8s"
$deploymentFile = Join-Path $k8sDir "deployment.yaml"
$content = Get-Content $deploymentFile -Raw
$content = $content -replace "PROJECT_ID", $ProjectId
$content = $content -replace ":latest", ":$Tag"
$content | Set-Content $deploymentFile -NoNewline
Write-Ok "Manifests updated with project: $ProjectId"

# ──────────────────────────────────────────────────────────────
# STEP 8: Deploy to Kubernetes
# ──────────────────────────────────────────────────────────────
Write-Step "Deploying to Kubernetes..."

kubectl apply -f "$k8sDir/namespace.yaml"
Write-Ok "Namespaces created"

kubectl apply -f "$k8sDir/configmap.yaml"
Write-Ok "ConfigMap applied"

kubectl apply -f "$k8sDir/volume.yaml"
Write-Ok "PersistentVolumeClaim created"

kubectl apply -f "$k8sDir/deployment.yaml"
Write-Ok "Deployments applied"

kubectl apply -f "$k8sDir/service.yaml"
Write-Ok "Services applied"

kubectl apply -f "$k8sDir/hpa.yaml"
Write-Ok "HorizontalPodAutoscaler applied"

# ──────────────────────────────────────────────────────────────
# STEP 9: Wait for rollout and get external IP
# ──────────────────────────────────────────────────────────────
Write-Step "Waiting for backend deployment rollout..."
kubectl rollout status deployment/brain-met-backend -n brain-met-prod --timeout=300s
Write-Ok "Backend pods ready"

Write-Step "Waiting for frontend deployment rollout..."
kubectl rollout status deployment/brain-met-frontend -n brain-met-prod --timeout=120s
Write-Ok "Frontend pods ready"

Write-Step "Waiting for external IP (LoadBalancer)..."
$maxAttempts = 30
$attempt = 0
$externalIp = ""

while ($attempt -lt $maxAttempts) {
    $externalIp = kubectl get svc frontend -n brain-met-prod -o jsonpath='{.status.loadBalancer.ingress[0].ip}' 2>$null
    if ($externalIp -and $externalIp -ne "") {
        break
    }
    $attempt++
    Write-Host "  Waiting for IP... ($attempt/$maxAttempts)" -ForegroundColor Gray
    Start-Sleep -Seconds 10
}

# ──────────────────────────────────────────────────────────────
# STEP 10: Summary
# ──────────────────────────────────────────────────────────────
Write-Host "`n" -NoNewline
Write-Host "============================================================" -ForegroundColor Green
Write-Host "  DEPLOYMENT COMPLETE" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Write-Host ""
Write-Host "  GCP Project  : $ProjectId" -ForegroundColor White
Write-Host "  GKE Cluster  : $ClusterName ($Zone)" -ForegroundColor White
Write-Host "  Backend Image: $BACKEND_IMAGE" -ForegroundColor White
Write-Host "  Frontend URL : http://$externalIp" -ForegroundColor Yellow
Write-Host ""
Write-Host "  Useful Commands:" -ForegroundColor Cyan
Write-Host "    kubectl get pods -n brain-met-prod"
Write-Host "    kubectl get services -n brain-met-prod"
Write-Host "    kubectl logs -f deployment/brain-met-backend -n brain-met-prod"
Write-Host "    kubectl top pods -n brain-met-prod"
Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
