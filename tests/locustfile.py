"""Load test for the deployed Azure ML endpoint.

    export ENDPOINT_KEY=...   (from Azure ML studio > Endpoints > Consume)
    locust -f tests/locustfile.py --host https://<endpoint>.<region>.inference.ml.azure.com \
           --headless -u 50 -r 5 -t 2m --csv outputs/load
"""
import json
import os

import pandas as pd
from locust import HttpUser, between, task

ROWS = pd.read_csv("data/prepared.csv").drop(
    columns=["cve_id", "pub_date", "is_exploited"]).head(10).to_dict(orient="records")


class EndpointUser(HttpUser):
    wait_time = between(0.5, 1.5)

    @task
    def score(self):
        self.client.post("/score", data=json.dumps({"data": ROWS}),
                         headers={"Content-Type": "application/json",
                                  "Authorization": f"Bearer {os.environ['ENDPOINT_KEY']}"})
