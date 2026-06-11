// Titans++ Jenkins Declarative Pipeline
//
// All stages run on the Jenkins agent directly.
// Jenkins container has Python3, pip, and Docker CLI installed.
// Docker socket is mounted from Colima: ~/.colima/default/docker.sock

pipeline {
    agent any

    triggers {
        pollSCM("H/5 * * * *")
    }

    environment {
        REGISTRY     = "localhost:5050"
        IMAGE_NAME   = "titans-gateway"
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
                    python3 -m pip install --quiet --break-system-packages ruff
                    python3 -m ruff check app/ common/ airflow/ --output-format=github
                """
            }
        }

        // ── Stage 2: Test ──────────────────────────────────────────────────────
        stage("Test") {
            steps {
                sh """
                    python3 -m pip install --quiet --break-system-packages \
                        torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
                    python3 -m pip install --quiet --break-system-packages \
                        -r requirements.txt pytest pytest-asyncio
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

        // ── Stage 5: Deploy (main branch only) ────────────────────────────────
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
            echo "Pipeline passed — API: http://localhost:8000  Jenkins: http://localhost:8090"
        }
        failure {
            echo "Pipeline FAILED — check stage logs above."
        }
        cleanup {
            sh "docker image prune -f"
        }
    }
}
