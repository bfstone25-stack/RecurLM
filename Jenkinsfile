// Titans++ Jenkins Declarative Pipeline
//
// GitHub ↔ Jenkins integration:
//   Jenkins polls GitHub every 5 minutes for new commits.
//   No public URL or webhook needed — works fully offline / behind NAT.
//   To reduce latency to ~30s, install the "GitHub" plugin in Jenkins and
//   enable "Build when a change is pushed to GitHub" in the job config.
//
// Stages: Lint → Test → Build → Publish → Deploy
// Images pushed to the local registry at localhost:5050 (no Docker Hub needed)

pipeline {
    agent any

    // ── Poll GitHub every 5 minutes ───────────────────────────────────────────
    triggers {
        pollSCM("H/5 * * * *")
    }

    environment {
        REGISTRY     = "localhost:5050"
        IMAGE_NAME   = "titans-gateway"
        // Short SHA tag for full traceability
        IMAGE_TAG    = "${REGISTRY}/${IMAGE_NAME}:${GIT_COMMIT.take(8)}"
        IMAGE_LATEST = "${REGISTRY}/${IMAGE_NAME}:latest"
    }

    options {
        buildDiscarder(logRotator(numToKeepStr: "10"))
        timeout(time: 30, unit: "MINUTES")
        disableConcurrentBuilds()
    }

    stages {

        // ── Stage 1: Lint ──────────────────────────────────────────────────────
        stage("Lint") {
            steps {
                sh """
                    python3 -m pip install --quiet ruff
                    python3 -m ruff check app/ common/ airflow/
                """
            }
        }

        // ── Stage 2: Test ──────────────────────────────────────────────────────
        stage("Test") {
            steps {
                sh """
                    python3 -m pip install --quiet -r requirements.txt pytest pytest-asyncio
                    python3 -m pytest tests/ -v --tb=short --junitxml=test-results.xml
                """
            }
            post {
                always {
                    junit "test-results.xml"
                }
            }
        }

        // ── Stage 3: Build Docker image ────────────────────────────────────────
        stage("Build") {
            steps {
                sh "docker build -t ${IMAGE_TAG} -t ${IMAGE_LATEST} ."
            }
        }

        // ── Stage 4: Publish to local registry ────────────────────────────────
        stage("Publish") {
            steps {
                sh """
                    docker push ${IMAGE_TAG}
                    docker push ${IMAGE_LATEST}
                """
            }
        }

        // ── Stage 5: Deploy ────────────────────────────────────────────────────
        // On main: pulls fresh image, restarts only the gateway container.
        stage("Deploy") {
            when { branch "main" }
            steps {
                sh """
                    docker compose pull titans-gateway
                    docker compose up -d --no-deps titans-gateway
                """
            }
        }
    }

    post {
        success {
            echo "✓ Pipeline passed — API: http://localhost:8000  Jenkins: http://localhost:8090"
        }
        failure {
            echo "✗ Pipeline FAILED — check the stage logs above."
        }
        cleanup {
            sh "docker image prune -f"
        }
    }
}
