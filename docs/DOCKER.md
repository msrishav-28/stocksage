# Optional container installation

The [native setup](DEVELOPMENT.md) remains available without Docker. This alternative requires an existing Docker installation with Compose v2. Use a checkout containing the Dockerfile and compose.yaml. Stop any native StockSage process using port 8000 first.

## First start

Run from the repository root. The API and worker share one image, so build it before starting the worker.

```sh
docker compose config --quiet
docker compose build api
docker compose run --rm --no-deps api python -m stocksage.api.admin create-user
docker compose up -d --wait
docker compose ps
```

Enter your username and passphrase at the interactive prompt. Open [StockSage](http://127.0.0.1:8000), sign in and run the synthetic example in the [user guide](USER_GUIDE.md). No external provider credentials are required for this example.

## Daily use

- Start with `docker compose up -d --wait`. Create accounts only when needed.
- Check [readiness](http://127.0.0.1:8000/health/ready) and inspect `docker compose logs --tail 50 api worker` if a run stalls.
- Wait for jobs to complete before running `docker compose down`. The named research volume retains accounts and runs. Removing that volume destroys the stored data.
- Rebuild the API image after code changes and recreate both containers. Keep one worker per volume.

The app listens on the host loopback interface. The shared volume at `/var/lib/stocksage` is separate from the native state directory. Existing native accounts do not appear automatically. Compose runs the API and worker only. The local launcher’s separate monitor is absent. Use an independent readiness check if needed.

Optional provider settings are listed in [Operations](OPERATIONS.md). Compose passes the listed environment variables at runtime. Keep secrets outside the build context and avoid sharing rendered configuration. This setup does not deploy to a cloud provider.
