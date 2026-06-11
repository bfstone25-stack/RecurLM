FROM jenkins/jenkins:lts-jdk17

USER root

# Python3 for Lint/Test stages + Docker CLI for Build/Publish stages
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
        docker.io \
    && rm -rf /var/lib/apt/lists/*

USER jenkins
