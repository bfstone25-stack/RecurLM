// Titans++ Jenkins Declarative Pipeline
//
// Lint + Test run inside a python:3.11-slim container (no Python needed on Jenkins host).
// Build + Publish + Deploy run on the Jenkins agent directly (needs Docker socket).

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
            agent {
                docker {
                    image "python:3.11-slim"
                    reuseNode true
                }
            }
            steps {
                sh """
                    pip install --quiet ruff
                    ruff check app/ common/ airflow/ --output-format=github
                """
            }
        }

        // ── Stage 2: Test ──────────────────────────────────────────────────────
        stage("Test") {
            agent {
                docker {
                    image "python:3.11-slim"
                    args  "-v /tmp/pip-cache:/root/.cache/pip"
                    reuseNode true
                }
            }
            steps {
                sh """
                    pip install --quiet torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
                    pip install --quiet -r requirements.txt pytest pytest-asyncio
                    pytest tests/ -v --tb=short --junitxml=test-results.xml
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
