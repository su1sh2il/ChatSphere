from dotenv import load_dotenv
load_dotenv()

from langsmith import Client

client = Client()

runs = list(
    client.list_runs(
        project_name="ChatbotSphere-project",
        limit=5
    )
)

print("\nLATEST LANGSMITH RUNS")

for run in runs:
    print(
        "Name:", run.name,
        "| Time:", run.start_time,
        "| ID:", run.id
    )

if runs:
    print("\nLatest trace URL:")
    print(client.get_run_url(run=runs[0]))